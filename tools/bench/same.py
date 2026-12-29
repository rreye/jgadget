#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Are the outputs of two builds of jgadget the same, byte by byte? Not a timing: the runs share the P cores.

    same.py run --repo TREE --out DIR [--case K...] [--np N...]
          Runs the compiled source tree TREE on smdev, in DIR/<K>/np<N>, with at most 8 ranks at the same time. Each case dumps
          the whole state (GDUMP) near its end; the two large ones stop there.
    same.py compare A B [--case K...] [--np N...]
          Compares gdump*, snapshot_*, energy.txt and info.txt of all those runs.

Exit status: 0 good, 1 a run failed or an output differs, 2 usage error or missing data.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
from bench import differences  # noqa: E402

DUMP = {"galaxy": 2000, "lcdm_gas": 600, "cluster": 20, "lcdm_gas_l": 10, "gassphere": 800}  # the longest first
STOP = ("cluster", "lcdm_gas_l")  # after the dump
RANKS = len(bench.MASK)


def run_all(todo):
    """Runs {name: (ranks, cmd, directory, environment)} with at most RANKS ranks at once; returns {name: exit status}."""
    pending, running, done = dict(todo), {}, {}
    try:
        while pending or running:
            for name, (ranks, cmd, where, env) in list(pending.items()):
                if ranks + sum(todo[k][0] for k in running) <= RANKS:
                    with open(where / "stdout.log", "w") as log:
                        running[name] = subprocess.Popen(cmd, cwd=where, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                         start_new_session=True)
                    del pending[name]
            time.sleep(0.05)
            for name in [k for k, p in running.items() if p.poll() is not None]:
                done[name] = running.pop(name).returncode
    finally:
        for p in running.values():
            os.killpg(p.pid, signal.SIGKILL)
    return done


def cmd_run(args):
    if bench.no_work():
        return 2
    todo = {}
    for case in sorted(args.case, key=list(DUMP).index):
        for n in args.np:
            run = args.out.resolve() / case / f"np{n}"
            bench.prepare(run, case)
            env = bench.environment("smdev", "17", stop=DUMP[case] if case in STOP else None)
            env["JGADGET_DUMP_STEPS"] = str(DUMP[case])
            todo[f"{case}/np{n}"] = (n, bench.command(run, case, "smdev", n, args.repo.resolve()), run, env)
    bad = [f"{name} (exit {rc})" for name, rc in run_all(todo).items() if rc != 0 or not list(todo[name][2].glob("output/gdump*"))]
    if bad:
        print(f"failed, or without a dump: {', '.join(bad)}", file=sys.stderr)
    return 1 if bad else 0


def cmd_compare(args):
    runs = [f"{case}/np{n}" for case in args.case for n in args.np]
    bad, files = 0, 0
    for name in runs:
        a, b = (d / name / "output" for d in (args.a, args.b))
        diff = differences(a, b)
        files += sum(1 for f in a.iterdir() if bench.OUTPUTS.fullmatch(f.name))
        if diff:
            bad += 1
            print(f"{name}: {diff}")
    print(f"{len(runs)} runs, {files} files: " + (f"{bad} runs DIFFER" if bad else "identical"))
    return 1 if bad else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repo", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.set_defaults(func=cmd_compare)
    for s in (r, c):
        s.add_argument("--case", nargs="+", choices=DUMP, default=list(DUMP))
        s.add_argument("--np", nargs="+", type=int, choices=range(1, RANKS + 1), default=[1, 4])
    try:
        args = p.parse_args(argv)
        return args.func(args)
    except SystemExit as e:
        return 2 if e.code else 0
    except (OSError, ValueError) as e:
        print(f"error: {e!r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
