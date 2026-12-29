#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Times the restart files of jgadget and of Gadget-2 C, with the cores, the parameters and the checks of bench.py.

  run    --campaign C --case K... --np N... --config G... --reps R --seconds S [--repo TREE] [--dry-run]
         Each repetition is two runs in $JGNG_WORK/bench/<C>/<K>/<G>/np<N>/r<i>. The first stops at S seconds, as both codes do with
         TimeLimitCPU, and writes its restart files. These are then taken out of the page cache, and the second run (resume/)
         reads them, does one step and stops. The restart files are deleted at the end. --repo: the compiled tree of jgadget.
  report --campaign C
         Median and range of each time, size, memory and cost of the first steps.

The times come from outside, the same way for both codes: inotify tells when each restart file is opened, changed and closed.
  write    from the first open to the last close, without `closing`: the data are in the page cache, not yet on the disk
  closing  from the last change of each file to its close. jgadget waits here for the disk (fsync); C does not
  start    from the launch of the second run to its first open: mpirun or the JVM, and the parameters
  read     from the first open to the last close; the data come from the disk
With NumFilesWrittenInParallel 1, as in the cases, the ranks take turns.

Exit status: 0 good, 1 a run failed or was invalid, 2 usage error, missing or inconsistent data.
"""
import argparse
import ctypes
import json
import os
import re
import select
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
from prof import limit_time  # noqa: E402

IN_MODIFY, IN_CLOSE_WRITE, IN_CLOSE_NOWRITE, IN_OPEN, IN_Q_OVERFLOW = 0x2, 0x8, 0x10, 0x20, 0x4000  # <sys/inotify.h>
RESTART = re.compile(r"restart\.\d+(\.tmp)?")  # jgadget writes restart.N.tmp and renames it
CACHED = 0.01  # part of the restart files that may stay in memory before they are read


# ================================================================ times of the files

class Events(threading.Thread):
    """Context manager: the events on the files of a directory, [(time, mask, name)] in `seen`."""

    def __init__(self, directory):
        super().__init__(daemon=True)
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.fd = self.libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
        if self.fd < 0 or self.libc.inotify_add_watch(self.fd, os.fsencode(directory),
                                                      IN_OPEN | IN_MODIFY | IN_CLOSE_WRITE | IN_CLOSE_NOWRITE) < 0:
            raise OSError(ctypes.get_errno(), f"inotify on {directory}")
        self.seen, self.done = [], threading.Event()

    def take(self):
        try:
            data = os.read(self.fd, 1 << 16)
        except BlockingIOError:
            return
        now, at = time.monotonic(), 0
        while at < len(data):
            _, mask, _, size = struct.unpack_from("iIII", data, at)
            self.seen.append((now, mask, data[at + 16:at + 16 + size].rstrip(b"\0").decode()))
            at += 16 + size

    def run(self):
        while not self.done.is_set():
            if select.select([self.fd], [], [], 0.2)[0]:
                self.take()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.join()
        self.take()
        os.close(self.fd)


def intervals(events):
    """The writing and the reading of the restart files, {"write": ..., "read": ...}; None for what did not happen."""
    opened, changed, write, read = {}, {}, [], []
    for t, mask, name in events:
        if mask & IN_Q_OVERFLOW:
            raise ValueError("inotify lost events")
        if not RESTART.fullmatch(name):
            continue
        if mask & IN_OPEN:
            opened[name] = t
            changed.pop(name, None)
        elif mask & IN_MODIFY:
            changed[name] = t
        elif mask & (IN_CLOSE_WRITE | IN_CLOSE_NOWRITE):
            if name not in opened:
                raise ValueError(f"{name} was closed and not opened")
            if mask & IN_CLOSE_WRITE:
                write.append((name, opened.pop(name), changed.pop(name, t), t))
            else:
                read.append((name, opened.pop(name), t))
    if opened:
        raise ValueError(f"not closed: {sorted(opened)}")
    return {"write": {"begin": min(w[1] for w in write), "changed": max(w[2] for w in write), "end": max(w[3] for w in write),
                      "files": len({w[0] for w in write}), "closing": sum(w[3] - w[2] for w in write)} if write else None,
            "read": {"begin": min(r[1] for r in read), "end": max(r[2] for r in read), "files": len({r[0] for r in read})} if read else None}


def cached_bytes(files):
    out = subprocess.run(["fincore", "-b", "-n", "-o", "RES", *map(str, files)], capture_output=True, text=True, check=True).stdout
    return sum(int(x) for x in out.split())


def drop_cache(files):
    """Writes the files to the disk and takes them out of the page cache; no privileges are needed."""
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    left = cached_bytes(files)
    if left > CACHED * sum(f.stat().st_size for f in files):
        raise RuntimeError(f"{left} bytes of the restart files are still in memory")


# ================================================================ runs

def resume_command(run, case, config, np_, repo):
    """bench.command() with RestartFlag 1, which goes after the parameter file."""
    cmd = bench.command(run, case, config, np_, repo)
    at = next(i for i, x in enumerate(cmd) if x.endswith(f"{case}.param")) + 1
    return cmd[:at] + ["1"] + cmd[at:]


def measure(run, case, config, n, seconds, repo):
    """The two runs of a repetition; returns the record, with "valid" and the reason in "why" if it is not."""
    out = run / "output"
    bound, env = n if bench.split_bind(config)[1] else 0, bench.environment(config, "17")
    rec = {"identity": bench.identity(case, config, "17", repo), "seconds": seconds, "valid": False, "why": ""}
    bench.prepare(run, case)
    limit_time(run / f"{case}.param", seconds)
    bench.wait_idle()
    with Events(out) as events:
        first = bench.execute(run, bench.command(run, case, config, n, repo), env, meta={"identity": rec["identity"]}, bound=bound)
    if not first["valid"]:
        return {**rec, "why": f"the first run is invalid, see {run / 'run.json'}"}
    files = [out / f"restart.{k}" for k in range(n)]
    write = intervals(events.seen)["write"]
    if write is None or write["files"] != n or not all(f.is_file() for f in files):
        return {**rec, "why": "the first run did not write a restart file for each rank"}
    steps = [[s, v[0]] for s, v in bench.read_cpu(out / "cpu.txt")]
    rec.update(write=write["end"] - write["begin"] - write["closing"], closing=write["closing"], bytes=sum(f.stat().st_size for f in files),
               rss_mb=first["rss_mb"], steps=steps)

    again = run / "resume"
    again.mkdir()
    for name in (f"{case}.param", "Config.sh"):
        shutil.copy2(run / name, again)
    limit_time(again / f"{case}.param", 0)  # it stops after one step
    drop_cache(files)
    bench.wait_idle()
    with Events(out) as events:
        launch = time.monotonic()
        second = bench.execute(again, resume_command(again, case, config, n, repo), env, meta={"identity": rec["identity"]}, bound=bound)
    if not second["valid"]:
        return {**rec, "why": f"the second run is invalid, see {again / 'run.json'}"}
    read = intervals(events.seen)["read"]
    if read is None or read["files"] != n:
        return {**rec, "why": "the second run did not read a restart file for each rank"}
    if [s for s, _ in bench.read_cpu(out / "cpu.txt")] != list(range(steps[-1][0] + 2)):
        return {**rec, "why": "the second run did not resume with the step after the last one"}
    return {**rec, "start": read["begin"] - launch, "read": read["end"] - read["begin"], "valid": True}


def cmd_run(args):
    root, failed = bench.WORK / "bench" / args.campaign, 0
    todo = list(bench.jobs(args.case, args.np, tuple(args.config), args.reps))
    for i, (case, n, config, r) in enumerate(todo, 1):
        run = root / case / config / f"np{n}" / f"r{r}"
        if (run / "restart.json").exists() and json.loads((run / "restart.json").read_text())["valid"]:
            continue
        if args.dry_run:
            print(run.relative_to(root))
            continue
        if run.exists():
            k = next(k for k in range(1, 1000) if not run.with_name(f"broken-{run.name}-{k}").exists())
            run.rename(run.with_name(f"broken-{run.name}-{k}"))
        try:
            rec = measure(run, case, config, n, args.seconds, args.repo.resolve())
        finally:
            for f in (run / "output").glob("restart.*"):
                f.unlink()
        (run / "restart.json").write_text(json.dumps(rec, indent=1) + "\n")
        failed += not rec["valid"]
        print(f"[{i}/{len(todo)}] {run.relative_to(root)}: " + (f"write {rec['write']:.2f} s, closing {rec['closing']:.2f} s, read {rec['read']:.2f} s"
              if rec["valid"] else f"INVALID, {rec['why']}"), flush=True)
    return 1 if failed else 0


# ================================================================ report

def cmd_report(args):
    root, data = bench.WORK / "bench" / args.campaign, {}
    for f in sorted(root.glob("*/*/np*/r*/restart.json")):
        rec = json.loads(f.read_text())
        if not rec["valid"]:
            print(f"left out, invalid: {f.parent.relative_to(root)}")
            continue
        case, config, n = f.parts[-5:-2]
        data.setdefault((case, int(n[2:]), config), []).append(rec)
    if not data:
        raise ValueError(f"no valid runs in {root}")
    last = {}
    for (case, n, config), runs in data.items():
        if any(r["identity"] != runs[0]["identity"] for r in runs):
            raise ValueError(f"{case}, np {n}, {config}: runs of different programs or options")
        last[case, n] = min([last.get((case, n), sys.maxsize)] + [r["steps"][-1][0] for r in runs])
    print("| case | np | configuration | runs | MB | write (s) | closing (s) | start (s) | read (s) | memory (MB) | first steps (s) |\n" + "|---" * 11 + "|")
    for (case, n, config), runs in sorted(data.items(), key=lambda kv: (kv[0][:2], bench.CONFIGS.index(kv[0][2]))):
        steps = bench.spread([dict(map(tuple, r["steps"]))[last[case, n]] for r in runs])
        print(f"| {case} | {n} | {config} | {len(runs)} | {statistics.median(r['bytes'] for r in runs) / 1e6:.0f} | "
              + " | ".join(bench.spread([r[k] for r in runs]) for k in ("write", "closing", "start", "read"))
              + f" | {statistics.median(r['rss_mb'] for r in runs):.0f} | {steps} |")
    print()
    for (case, n), step in sorted(last.items()):
        print(f"{case}, np {n}: the first steps are steps 0-{step}, the start-up included")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", nargs="+", choices=bench.CASES, required=True)
    r.add_argument("--np", nargs="+", type=int, choices=range(1, len(bench.MASK) + 1), required=True)
    r.add_argument("--config", nargs="+", choices=bench.CONFIGS, required=True)
    r.add_argument("--reps", type=int, required=True)
    r.add_argument("--seconds", type=float, required=True, help="time limit of the first run")
    r.add_argument("--repo", type=Path, default=bench.REPO, metavar="TREE")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_run)
    q = sub.add_parser("report")
    q.set_defaults(func=cmd_report)
    for s in (r, q):
        s.add_argument("--campaign", required=True)
    args = p.parse_args(argv)
    try:
        if not re.fullmatch(r"[\w.-]+", args.campaign):
            raise ValueError("--campaign: letters, digits, _ . - only")
        return 2 if bench.no_work() else args.func(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"restart.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
