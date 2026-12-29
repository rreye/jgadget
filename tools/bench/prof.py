#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Profiles jgadget and Gadget-2 C with the cores, the parameters and the checks of bench.py, one run at a time.

    prof.py run --campaign C --case lcdm_gas --np 1 8 --config smdev-bind --tool ap jfr

Tools (the files are in $JGNG_WORK/bench/<campaign>/<case>/<config>/np<n>/<tool>/):
  ap            async-profiler, CPU samples and allocations, one ap-<pid>.jfr per JVM (Java)
  jfr           Flight Recorder, its "profile" settings: samples, GC and JIT (Java)
  perf-record   perf.data with the user cycles and instructions by function; Java also writes the map of its compiled methods
  perf-stat     stat.csv with the hardware counters of the P cores, user mode
  comm          CommProfile, commprof.<rank>.tsv; comm-barrier separates the wait before the collectives (Java)

A profiled run gives proportions, not times: the times come from bench.py. With --seconds, check first in cpu.txt of a whole
run that its first part has the same proportions. ap, perf-record and perf-stat need
kernel.perf_event_paranoid <= 1.

Exit status: 0 good, 1 a run failed or was invalid, 2 usage error or perf not permitted.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

AP_LIB = Path("opt/async-profiler-4.6/lib/libasyncProfiler.so")  # in $JGNG_WORK
PARANOID = Path("/proc/sys/kernel/perf_event_paranoid")
TOOLS = ("ap", "jfr", "perf-record", "perf-stat", "comm", "comm-barrier")
JAVA_ONLY = {"ap", "jfr", "comm", "comm-barrier"}
NEED_PERF = {"ap", "perf-record", "perf-stat"}
LINES = "-XX:+UnlockDiagnosticVMOptions -XX:+DebugNonSafepoints"
TOPDOWN = "{cpu_core/slots/u,cpu_core/topdown-retiring/u,cpu_core/topdown-bad-spec/u,cpu_core/topdown-fe-bound/u,cpu_core/topdown-be-bound/u}"
EVENTS = ("cycles", "instructions", "fp_arith_inst_retired.scalar_double", "fp_arith_inst_retired.128b_packed_double",
          "fp_arith_inst_retired.256b_packed_double", "mem_load_retired.l2_miss", "mem_load_retired.l3_miss",
          "dtlb_load_misses.walk_active", "memory_activity.stalls_l3_miss")


def is_java(config):
    return not config.startswith("c")


def jvm_options(tool, run):
    """What the tool adds to the options of the JVM."""
    return {"ap": f"{LINES} -agentpath:{bench.WORK / AP_LIB}=start,event=cpu,interval=5ms,alloc=512k,jfr,file={run}/ap-%p.jfr",
            "jfr": f"{LINES} -XX:StartFlightRecording=settings=profile,filename={run}/",
            "perf-record": f"{LINES} -XX:+DumpPerfMapAtExit",
            "comm-barrier": "-Djgadget.commprof.barrier=true"}.get(tool, "")


def wrap(tool, run, cmd):
    """The command under perf, inside the taskset of bench.command()."""
    if tool == "perf-record":
        perf = ["perf", "record", "-q", "-F", "999", "-e", "cpu_core/cycles/u,cpu_core/instructions/u", "-o", str(run / "perf.data"), "--"]
    elif tool == "perf-stat":
        perf = ["perf", "stat", "-x", ";", "-o", str(run / "stat.csv"), "-e", TOPDOWN,
                "-e", ",".join(f"cpu_core/{e}/u" for e in EVENTS), "--"]
    else:
        return cmd
    return cmd[:3] + perf + cmd[3:]


def environment(tool, run, config):
    env = bench.environment(config, "17", jvm_options(tool, run))
    if tool.startswith("comm"):
        env.update(JGADGET_MAIN="es.udc.gac.jgadget.comm.CommProfile", JGADGET_CP=str(bench.REPO / "target" / "test-classes"))
    return env


def limit_time(param, seconds):
    """Both codes stop after the step that passes `seconds`: 0.85 TimeLimitCPU."""
    text, n = re.subn(r"^(TimeLimitCPU\s+)\S+", lambda m: f"{m.group(1)}{seconds / 0.85:.1f}", param.read_text(), flags=re.M)
    if n != 1:
        raise ValueError(f"{param} has {n} lines for TimeLimitCPU")
    param.write_text(text)


def cmd_run(args):
    if NEED_PERF & set(args.tool) and int(PARANOID.read_text()) > 1:
        print("prof.py: kernel.perf_event_paranoid must be 1 or less", file=sys.stderr)
        return 2
    todo = [(case, n, config, tool) for case in args.case for n in args.np for config in args.config for tool in args.tool
            if is_java(config) or tool not in JAVA_ONLY]
    failed = 0
    for i, (case, n, config, tool) in enumerate(todo, 1):
        run = bench.WORK / "bench" / args.campaign / case / config / f"np{n}" / tool
        if (run / "run.json").exists() and json.loads((run / "run.json").read_text())["valid"]:
            continue
        if args.dry_run:
            print(run)
            continue
        if run.exists():
            k = next(k for k in range(1, 1000) if not run.with_name(f"broken-{tool}-{k}").exists())
            run.rename(run.with_name(f"broken-{tool}-{k}"))
        bench.prepare(run, case)
        if args.seconds:
            limit_time(run / f"{case}.param", args.seconds)
        busy = bench.wait_idle()
        rec = bench.execute(run, wrap(tool, run, bench.command(run, case, config, n)), environment(tool, run, config),
                            bound=n if bench.split_bind(config)[1] else 0,
                            meta={"identity": bench.identity(case, config, "17"), "tool": tool, "seconds": args.seconds, "busy_before": round(busy, 3)})
        for f in (run / "output").glob("restart.*"):
            f.unlink()
        failed += not rec["valid"]
        print(f"[{i}/{len(todo)}] {run.relative_to(bench.WORK / 'bench')}: {rec['wall']:.1f} s"
              + ("" if rec["valid"] else f"  INVALID (exit {rec['exit']}, outside {rec['outside']}, bound {rec['bound']}, "
                 f"others {rec['foreign_cpus']} CPUs)"), flush=True)
    return 1 if failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--campaign", required=True)
    r.add_argument("--case", nargs="+", required=True, choices=bench.CASES)
    r.add_argument("--np", nargs="+", required=True, type=int)
    r.add_argument("--config", nargs="+", required=True, choices=bench.CONFIGS)
    r.add_argument("--tool", nargs="+", required=True, choices=TOOLS)
    r.add_argument("--seconds", type=float, help="stop the run early, as TimeLimitCPU does")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_run)
    args = p.parse_args(argv)
    try:
        return 2 if bench.no_work() else args.func(args)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"prof.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
