#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing of jgadget and of Gadget-2 C on this machine: one run at a time, on the P cores only.

  run     --campaign C --case K... --np N... --config G... --reps R [--jdk J] [--build LABEL=DIR... | --repo TREE]
          [--stop-after-step S] [--dry-run]
          Runs what is missing of the campaign, in $JGNG_WORK/bench/<C>/<K>/<G>/np<N>/r<i>. The configurations are
          interleaved and their order changes with the repetition. It can be stopped (Ctrl-C) and started again: complete
          runs are kept and a broken one is moved aside. Before each run it waits for an idle machine, and gives up
          after IDLE_WAIT seconds.
  report  --campaign C [--skip-steps S]
          Median and range of the wall-clock time and of the columns of cpu.txt, and ratios to C with the same binding. With
          --skip-steps, also the steady state: cpu.txt at the end minus cpu.txt after step S.
  scaling --campaign C
          For each configuration, total with each np, speed-up and efficiency against its own np 1, and ratio to C at the same np.
  compare --campaign C --base LABEL --new LABEL --column COL
          Two builds of jgadget: median and range of the total and of COL, "better" or "worse" when the ranges do not touch,
          and byte identity of the outputs of all their runs. A configuration with runs of only one of them is named at the end.

With --build, the Java configurations run once for each compiled source tree, as <config>@LABEL, instead of with this one. With
--repo they run with the compiled tree TREE and keep their names: for a long campaign, which must not see changes in this one.

Configurations: c (gadget2-ref variant bench), c-native (variant native), smdev and niodev (jgadget on FastMPJ). With the
suffix -bind each rank is also bound to a P core of its own, with both of its CPUs, by mpirun --bind-to core or by
fmpjrun -cpu-bind core; such a run is invalid unless exactly np different cores were bound. mpjx-multicore and mpjx-niodev,
also with -bind, are jgadget on MPJ Express (MPJ_HOME), launched by mpjexpress.py; only `run`, `report` and `scaling` know them.
Every process runs under `taskset -c MASK`, one CPU of each P core, and the affinity of every thread is read from /proc
during the run. So is the CPU time of the rest of the machine. A run is invalid, and is never reported, if it fails, if a
thread that can run outside MASK uses more than OUTSIDE_CPU seconds, if no thread was seen, or if other processes used more than FOREIGN_BUSY CPUs, on average
over FOREIGN_WINDOW seconds, at any time. `report` refuses to mix runs of one configuration that were made with different programs or options.

Exit status: 0 good, 1 a run failed or was invalid, a total is worse or an output differs, 2 usage error, missing or
inconsistent data.
"""
import argparse
import filecmp
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["JGNG_WORK"]) if os.environ.get("JGNG_WORK") else None  # see no_work()
CPUFREQ = "/sys/devices/system/cpu/cpu{}/cpufreq"  # not every machine has it
MASK = (0, 2, 4, 6, 8, 10, 12, 14)  # i7-12700: the first CPU of each P core
CONFIGS = tuple(c + b for b in ("", "-bind") for c in ("c", "c-native", "smdev", "niodev"))
MPJX = tuple(f"mpjx-{d}{b}" for b in ("", "-bind") for d in ("multicore", "niodev"))
JDKS = {"17": "/usr/lib/jvm/temurin-17-jdk-amd64", "25": "/usr/lib/jvm/java-25-openjdk-amd64"}
# Fixed before any comparison with C. The heap is a ceiling for one JVM: smdev has one, niodev one for each rank.
JVM_OPTS = {"smdev": "-Xms8g -Xmx8g -XX:+UseG1GC", "niodev": "-Xms2g -Xmx2g -XX:+UseG1GC"}
JVM_OPTS.update({"mpjx-multicore": JVM_OPTS["smdev"], "mpjx-niodev": JVM_OPTS["niodev"]})
BOXES = {"lcdm_gas_l": "100000.0", "lcdm_gas_xl": "200000.0"}
CASES = ("gassphere", "lcdm_gas", "galaxy", "cluster", *BOXES)
# Memory only, for both codes: what gassphere needs with 8 tasks.
MEMORY = {"gassphere": {"PartAllocFactor": "3", "TreeAllocFactor": "2"}}
COLUMNS = ("total", "gravity", "hydro", "domain", "potential", "predict", "kicks", "snapshot", "tree walk", "tree build",
           "grav comm", "grav imbal", "sph walk", "sph comm", "sph imbal", "ensure ngb", "pm", "peano")
IDLE_BUSY = 0.4      # CPUs busy, of all those of the machine
IDLE_SECONDS = 3
FOREIGN_BUSY = 0.5    # CPUs used by processes that are not of the run
FOREIGN_WINDOW = 10
RUN_LIMIT = 3600     # seconds of a run; the longest known takes 1430
OUTSIDE_CPU = 0.05     # Open MPI starts in each task an idle thread, "fuse", that may run on every CPU
IDLE_WAIT = 600
OUTPUTS = re.compile(r"gdump.*|snapshot_.*|energy\.txt|info\.txt")  # without times: equal in two equal runs


def no_work():
    """Whether JGNG_WORK is not defined; it says then what to do."""
    if WORK is None:
        print("source tools/env.sh first", file=sys.stderr)
    return WORK is None


# ================================================================ machine

def parse_cpus(text):
    """The CPUs of a list such as 0-3,8."""
    out = set()
    for part in text.strip().split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def busy_cpus(before, after):
    """CPUs in use between two readings of the first line of /proc/stat, given the number of CPUs of the machine."""
    d = [b - a for a, b in zip(before, after)]
    return (1 - (d[3] + d[4]) / max(sum(d[:8]), 1)) * os.cpu_count()


def _stat():
    return [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]


def foreign_cpus(samples, window=FOREIGN_WINDOW):
    """The largest use of CPU by others over `window` seconds, from [(time, CPU s of the machine, CPU s of the run)]."""
    worst, i = 0.0, 0
    for k in range(len(samples)):
        while i + 1 < k and samples[k][0] - samples[i + 1][0] >= window:
            i += 1
        dt = samples[k][0] - samples[i][0]
        if dt >= window:
            worst = max(worst, ((samples[k][1] - samples[i][1]) - (samples[k][2] - samples[i][2])) / dt)
    return worst


def wait_idle(limit=IDLE_WAIT):
    """The CPUs in use when the machine is idle; RuntimeError if it is not after `limit` seconds."""
    end = time.monotonic() + limit
    while True:
        a = _stat()
        time.sleep(IDLE_SECONDS)
        busy = busy_cpus(a, _stat())
        if busy <= IDLE_BUSY:
            return busy
        if time.monotonic() > end:
            raise RuntimeError(f"the machine is not idle: {busy:.2f} CPUs busy")


def core_cpus(cpu):
    return parse_cpus(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text())


def cpufreq(cpu, name):
    """The text of a file of cpufreq; None if the machine does not have it."""
    try:
        return (Path(CPUFREQ.format(cpu)) / name).read_text().strip()
    except OSError:
        return None


def descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for task in Path(f"/proc/{p}/task").iterdir():
                todo += [int(x) for x in (task / "children").read_text().split()]
        except OSError:
            pass
    return out


class Watcher(threading.Thread):
    """Reads the affinity of every thread below a process, the frequency of the CPUs of the mask and the memory in use."""

    def __init__(self, pid, mask=MASK, period=1.0, bind=False):
        super().__init__(daemon=True)
        self.pid, self.mask, self.period = pid, set(mask), period
        self.cores = {frozenset(core_cpus(c)) for c in mask} if bind else set()
        self.bound = set()
        self.outside, self.seen, self.mhz, self.rss_kb = {}, set(), [], 0
        self.use, self.cpu, self.total = [], {}, 0.0
        self.done = threading.Event()

    def sample(self):
        rss, hz, alive = 0, os.sysconf("SC_CLK_TCK"), 0.0
        for p in descendants(self.pid):
            try:
                fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
                self.cpu[p] = (int(fields[11]) + int(fields[12])) / hz  # utime + stime; kept when the process ends
                alive += self.cpu[p] + (int(fields[13]) + int(fields[14])) / hz  # and those of its children that ended
                tasks = list(Path(f"/proc/{p}/task").iterdir())
            except OSError:
                continue
            for task in tasks:
                try:
                    text = (task / "status").read_text()
                    f = (task / "stat").read_text().rsplit(")", 1)[1].split()
                except OSError:
                    continue
                cpus = parse_cpus(re.search(r"^Cpus_allowed_list:\s*(\S+)", text, re.M).group(1))
                self.seen.add(int(task.name))
                if cpus in self.cores:
                    self.bound.add(frozenset(cpus))
                elif not cpus <= self.mask:
                    if (int(f[11]) + int(f[12])) / hz > OUTSIDE_CPU:
                        self.outside[int(task.name)] = re.search(r"^Name:\s*(.*)", text).group(1)
                if int(task.name) == p and (m := re.search(r"^VmRSS:\s*(\d+)", text, re.M)):
                    rss += int(m.group(1))
        s = _stat()
        # a process that ends takes with it what it used since the last sample, unless its parent has waited for it
        self.total = max(self.total, alive, sum(self.cpu.values()))
        self.use.append((time.monotonic(), (sum(s[:3]) + sum(s[5:8])) / hz, self.total))
        self.rss_kb = max(self.rss_kb, rss)
        khz = [int(f) for c in sorted(self.mask) if (f := cpufreq(c, "scaling_cur_freq")) is not None]
        if khz:
            self.mhz.append(max(khz) / 1000)

    def run(self):
        self.done.wait(0.2)  # taskset itself starts with the affinity of the shell
        while not self.done.is_set():
            self.sample()
            self.done.wait(self.period)


# ================================================================ runs

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def classes_sha(root):
    h = hashlib.sha256()
    for f in sorted(Path(root).rglob("*.class")):
        h.update(str(f.relative_to(root)).encode() + f.read_bytes())
    return h.hexdigest()[:16]


def split_bind(config):
    return config.removesuffix("-bind"), config.endswith("-bind")


def identity(case, config, jdk, repo=REPO, stop=None):
    """What must be equal in all the repetitions of a configuration."""
    config, bind = split_bind(config)
    if config.startswith("c"):
        exe = c_build(case, config) / "Gadget2"
        return {"program": sha(exe), "opts": (c_build(case, config) / "OPTS").read_text().strip(), "bind": bind}
    name, variable = ("mpjexpress", "MPJ_HOME") if config.startswith("mpjx-") else ("fastmpj", "FMPJ_HOME")
    home = Path(os.environ[variable])
    jar = {"smdev": "smdev-shared.jar", "niodev": "niodev.jar", "mpjx-multicore": "smpdev.jar", "mpjx-niodev": "mpj.jar"}[config]
    cut = {} if stop is None else {"stop_after_step": stop}
    return {**cut, "program": classes_sha(repo / "target" / "classes"), "jvm": JVM_OPTS[config], "jdk": JDKS[jdk],
            "opts": (c_build(case, "c") / "OPTS").read_text().strip(), name: home.name, "bind": bind,
            "device": sha(home / "lib" / jar)}


def c_build(case, config):
    return WORK / "ref" / "build" / f"{case}-{'native' if config == 'c-native' else 'bench'}"


def config_options(opts_text, extra=()):
    """Config.sh lines for jgadget from the -D options of a C build (OPTS file)."""
    opts = [t[2:] for t in opts_text.split() if t.startswith("-D")]
    return opts + [e for e in extra if e not in opts]


def prepare(run, case):
    """Writes the parameter file and Config.sh; the parameters are the same for both codes."""
    output = run / "output"
    dist = WORK / "src" / "Gadget-2.0.7"
    params = dist / "Gadget2" / "parameterfiles"
    base = "lcdm_gas" if case in BOXES else case
    ics = WORK / "ics" / f"{case}.dat" if case in BOXES else dist / "ICs" / f"{case}_littleendian.dat"
    values = {"InitCondFile": str(ics), "OutputDir": f"{output}/", **MEMORY.get(case, {})}
    text = (params / f"{base}.param").read_text()
    if re.search(r"^OutputListFilename", text, re.M):
        values["OutputListFilename"] = str(params / "outputs_lcdm_gas.txt")
    if case in BOXES:
        values["BoxSize"] = BOXES[case]
    # Gadget-2 copies the paths unchecked into char[100]: with a longer one it can end with status 0 and no simulation
    for tag in ("InitCondFile", "OutputDir", "OutputListFilename"):
        if (n := len(values.get(tag, "").encode())) > 99:
            raise ValueError(f"{tag} has {n} characters and Gadget-2 holds 99 at most: {values[tag]}; use a shorter JGNG_WORK, "
                             "campaign or output directory")
    for tag, value in values.items():
        text, n = re.subn(rf"^({tag}\s+)\S+", lambda m, v=value: m.group(1) + v, text, flags=re.M)
        if n != 1:
            raise ValueError(f"{base}.param has {n} lines for {tag}")
    output.mkdir(parents=True)
    (run / f"{case}.param").write_text(text)
    options = config_options((c_build(case, "c") / "OPTS").read_text())
    (run / "Config.sh").write_text("\n".join(options) + "\n")


def command(run, case, config, np_, repo=REPO):
    pin = ["taskset", "-c", ",".join(map(str, MASK))]
    config, bind = split_bind(config)
    if config.startswith("c"):
        return pin + ["mpirun", "--bind-to", "core" if bind else "none", "-np", str(np_), str(c_build(case, config) / "Gadget2"),
                      f"{case}.param"]
    args = [str(run / f"{case}.param"), "--config", str(run / "Config.sh")]
    if config.startswith("mpjx-"):
        cores = ["--cores", *(",".join(map(str, sorted(core_cpus(c)))) for c in MASK[:np_])] if bind else []
        return pin + [sys.executable, str(Path(__file__).resolve().with_name("mpjexpress.py")), config.removeprefix("mpjx-"), str(np_),
                      str(repo / "target" / "classes"), *cores, "--", *args]
    return pin + [str(repo / "bin" / "jgadget"), str(np_), *args]


def environment(config, jdk, extra_jvm="", stop=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("JGADGET_") and k != "JAVA_TOOL_OPTIONS"}
    config, bind = split_bind(config)
    if not config.startswith("c"):
        # bin/jgadget passes JGADGET_JVM_OPTS to fmpjrun, so an option of fmpjrun can go there too
        opts = f"{JVM_OPTS[config]} {'-cpu-bind core' if bind and not config.startswith('mpjx-') else ''} {extra_jvm}"
        env.update(JAVA_HOME=JDKS[jdk], JGADGET_DEV=config, JGADGET_JVM_OPTS=" ".join(opts.split()))
        if stop is not None:
            env["JGADGET_STOP_AFTER_STEP"] = str(stop)
    return env


def execute(run, cmd, env, mask=MASK, meta=None, bound=0, limit=RUN_LIMIT):
    """Runs cmd in `run` and writes run.json; returns the record. `bound`: the number of cores that must be bound, if any.
    The process group dies with an interruption, and after `limit` seconds: a run whose ranks wait for one that failed."""
    t0 = time.monotonic()
    with open(run / "stdout.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        w = Watcher(p.pid, mask, bind=bound > 0)
        w.start()
        try:
            rc = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            rc = p.wait()
        except BaseException:
            os.killpg(p.pid, signal.SIGKILL)
            raise
        finally:
            w.done.set()
            wall = time.monotonic() - t0
            w.join()
    record = {**(meta or {}), "command": cmd, "exit": rc, "wall": wall, "threads": len(w.seen),
              "outside": sorted(set(w.outside.values())), "bound": sorted(min(c) for c in w.bound), "max_mhz": statistics.median(w.mhz) if w.mhz else None,
              "foreign_cpus": round(foreign_cpus(w.use), 3), "rss_mb": w.rss_kb // 1024, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    record["valid"] = rc == 0 and not w.outside and len(w.seen) > 0 and record["foreign_cpus"] <= FOREIGN_BUSY \
        and len(w.bound) == bound
    (run / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def jobs(cases, nps, configs, reps):
    """(case, np, config, rep) with the configurations interleaved, starting with another one in each repetition."""
    for r in range(1, reps + 1):
        for case in cases:
            for n in nps:
                k = (r - 1) % len(configs)
                for config in configs[k:] + configs[:k]:
                    yield case, n, config, r


def parse_builds(texts):
    """{label: tree} from LABEL=DIR; ValueError if a tree is not compiled."""
    out = {}
    for text in texts:
        label, _, where = text.partition("=")
        root = Path(where).resolve()
        if not re.fullmatch(r"[\w.-]+", label) or not where or label in out:
            raise ValueError(f"--build {text}: LABEL=DIR, with a different label for each tree")
        if not (root / "bin" / "jgadget").is_file() or not (root / "target" / "classes").is_dir():
            raise ValueError(f"--build {text}: no bin/jgadget or target/classes")
        out[label] = root
    return out


def cmd_run(args):
    root = WORK / "bench" / args.campaign
    if (args.build or args.stop_after_step is not None) and any(c.startswith("c") for c in args.config):
        raise ValueError("--build and --stop-after-step are for the Java configurations only")
    if args.stop_after_step is not None and any(c in MPJX for c in args.config):
        raise ValueError("--stop-after-step: a run on MPJ Express can only be checked if it goes to the end")
    if args.build and args.repo != REPO:
        raise ValueError("--build or --repo, not both")
    variants = {f"{c}@{label}": (c, repo) for c in args.config for label, repo in parse_builds(args.build).items()} \
        or {c: (c, REPO if c.startswith("c") or args.repo == REPO else parse_builds([f"repo={args.repo}"])["repo"]) for c in args.config}
    ids, failed = {}, 0
    todo = list(jobs(args.case, args.np, tuple(variants), args.reps))
    for i, (case, n, variant, r) in enumerate(todo, 1):
        config, repo = variants[variant]
        name = variant if args.jdk == "17" or config.startswith("c") else f"{variant}-jdk{args.jdk}"
        run = root / case / name / f"np{n}" / f"r{r}"
        if (run / "run.json").exists() and json.loads((run / "run.json").read_text())["valid"]:
            continue
        if args.dry_run:
            print(run.relative_to(root))
            continue
        if run.exists():
            k = next(k for k in range(1, 1000) if not run.with_name(f"broken-{run.name}-{k}").exists())
            run.rename(run.with_name(f"broken-{run.name}-{k}"))
        if (case, variant) not in ids:
            ids[case, variant] = identity(case, config, args.jdk, repo, args.stop_after_step)
        prepare(run, case)
        busy = wait_idle()
        rec = execute(run, command(run, case, config, n, repo), environment(config, args.jdk, stop=args.stop_after_step),
                      bound=n if split_bind(config)[1] else 0,
                      meta={"identity": ids[case, variant], "busy_before": round(busy, 3), "governor": cpufreq(0, "scaling_governor")})
        for f in (run / "output").glob("restart.*"):
            f.unlink()
        failed += not rec["valid"]
        print(f"[{i}/{len(todo)}] {run.relative_to(root)}: {rec['wall']:.1f} s"
              + ("" if rec["valid"] else f"  INVALID (exit {rec['exit']}, outside the mask: {rec['outside']}, cores bound: {rec['bound']}, others: {rec['foreign_cpus']} CPUs)"), flush=True)
    return 1 if failed else 0


# ================================================================ report

def read_cpu(path):
    """[(step, [the columns of cpu.txt])]; a half-written end is a ValueError."""
    lines = Path(path).read_text().splitlines()
    out = []
    for head, values in zip(lines[::2], lines[1::2], strict=True):
        m = re.match(r"Step (\d+), Time", head)
        v = [float(x) for x in values.split()]
        if not m or len(v) != len(COLUMNS):
            raise ValueError(f"{path}: unexpected lines {head!r}, {values!r}")
        out.append((int(m.group(1)), v))
    return out


def steady(cpu, skip):
    """The columns at the end minus those after step `skip`."""
    base = dict(cpu).get(skip)
    if base is None or cpu[-1][0] <= skip:
        raise ValueError(f"no step {skip} before the last one, {cpu[-1][0]}")
    return [b - a for a, b in zip(base, cpu[-1][1])]


def load(campaign):
    """{(case, config, np): [run]} of the valid runs. ValueError when a configuration mixes identities."""
    out = {}
    root = WORK / "bench" / campaign
    for f in sorted(root.glob("*/*/np*/r*/run.json")):
        rec = json.loads(f.read_text())
        if not rec["valid"]:
            print(f"left out, invalid: {f.parent.relative_to(root)}")
            continue
        rec["cpu"] = read_cpu(f.parent / "output" / "cpu.txt")
        rec["output"] = f.parent / "output"
        case, config, n = f.parts[-5:-2]
        out.setdefault((case, config, int(n[2:])), []).append(rec)
    for key, runs in out.items():
        if any(r.get("identity") != runs[0].get("identity") for r in runs):
            raise ValueError(f"{key}: runs of different programs or options")
        if len({r["cpu"][-1][0] for r in runs}) > 1:
            raise ValueError(f"{key}: runs with different numbers of steps")
    if not out:
        raise ValueError(f"no valid runs in {root}")
    return out


def spread(values):
    return f"{statistics.median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def reference(config):
    """The configuration of C that `config` is compared with: the one with the same binding."""
    return "c-bind" if "-bind" in config else "c"


def cmd_report(args):
    data = load(args.campaign)
    for case, n in sorted({(k[0], k[2]) for k in data}, key=lambda x: (CASES.index(x[0]) if x[0] in CASES else 99, x[1])):
        mine = {k[1]: v for k, v in data.items() if (k[0], k[2]) == (case, n)}
        print(f"\n### {case}, np {n}\n")
        for config, runs in mine.items():
            mhz = runs[0]["max_mhz"]
            print(f"- {config}: {len(runs)} runs, last step {runs[0]['cpu'][-1][0]}, wall {spread([r['wall'] for r in runs])} s, "
                  f"{runs[0]['rss_mb']} MB, {'unknown' if mhz is None else f'{mhz:.0f}'} MHz")
        views = [("whole run", lambda r: r["cpu"][-1][1])]
        if args.skip_steps is not None:
            views.append((f"after step {args.skip_steps}", lambda r: steady(r["cpu"], args.skip_steps)))
        for title, of in views:
            med = {c: [statistics.median(x) for x in zip(*map(of, runs))] for c, runs in mine.items()}
            others = [c for c in med if reference(c) in med and c != reference(c)]
            print(f"\n{title} (s; medians)\n\n| | " + " | ".join(med) + "".join(f" | {c}/{reference(c)}" for c in others) + " |")
            print("|---" * (1 + len(med) + len(others)) + "|")
            for k, column in enumerate(COLUMNS):
                if max(v[k] for v in med.values()) < 0.005 * max(v[0] for v in med.values()):
                    continue
                ratios = [f"{med[c][k] / med[reference(c)][k]:.2f}" if med[reference(c)][k] > 0 else "-" for c in others]
                print(f"| {column} | " + " | ".join([f"{v[k]:.2f}" for v in med.values()] + ratios) + " |")
    return 0


def cmd_scaling(args):
    data = load(args.campaign)
    med = {k: statistics.median(r["cpu"][-1][1][0] for r in runs) for k, runs in data.items()}
    for case in sorted({k[0] for k in data}, key=lambda c: CASES.index(c) if c in CASES else 99):
        print(f"\n### {case}\n\n| configuration | np | runs | total (s) | speed-up | efficiency | /C |\n" + "|---" * 7 + "|")
        for key in sorted((k for k in data if k[0] == case), key=lambda k: (k[1], k[2])):
            _, config, n = key
            one, ref = med.get((case, config, 1)), med.get((case, reference(config), n))
            up = one / med[key] if one else None
            print(f"| {config} | {n} | {len(data[key])} | {spread([r['cpu'][-1][1][0] for r in data[key]])} | "
                  + (f"{up:.2f} | {up / n:.2f}" if up else "- | -")
                  + (f" | {med[key] / ref:.2f} |" if ref and config != reference(config) else " | - |"))
    return 0


# ================================================================ two builds

def verdict(base, new):
    """Of times: "better" or "worse" only if the two ranges do not touch."""
    return "better" if max(new) < min(base) else "worse" if min(new) > max(base) else "same"


def differences(a, b):
    """Names of the output files (OUTPUTS) that differ or are missing in one of two output directories."""
    fa, fb = ({f.name for f in Path(d).iterdir() if OUTPUTS.fullmatch(f.name)} for d in (a, b))
    if not fa or not fb:
        raise ValueError(f"no output files in {b if fa else a}")
    return sorted((fa ^ fb) | {n for n in fa & fb if not filecmp.cmp(Path(a) / n, Path(b) / n, shallow=False)})


def cmd_compare(args):
    data = load(args.campaign)
    keys = sorted({(case, config.split("@")[0], n) for case, config, n in data if config.split("@")[1:] in ([args.base], [args.new])})
    pairs = [((case, f"{config}@{args.base}", n), (case, f"{config}@{args.new}", n)) for case, config, n in keys]
    missing = [k for pair in pairs for k in pair if k not in data]
    pairs = [(a, b) for a, b in pairs if a in data and b in data]
    if not pairs:
        raise ValueError(f"no configuration has runs of both {args.base} and {args.new}")
    failed = 0
    print(f"| case | configuration | np | column | {args.base} (s) | {args.new} (s) | change | verdict |\n" + "|---" * 8 + "|")
    for a, b in pairs:
        for column in dict.fromkeys(("total", args.column)):
            old, new = ([r["cpu"][-1][1][COLUMNS.index(column)] for r in data[k]] for k in (a, b))
            change = statistics.median(new) / statistics.median(old) - 1 if statistics.median(old) > 0 else 0
            result = verdict(old, new)
            failed += column == "total" and result == "worse"
            print(f"| {a[0]} | {a[1].split('@')[0]} | {a[2]} | {column} | {spread(old)} | {spread(new)} | {100 * change:+.1f} % | {result} |")
    print()
    for a, b in pairs:
        first, *others = data[a] + data[b]
        bad = {str(r["output"]): d for r in others if (d := differences(first["output"], r["output"]))}
        failed += bool(bad)
        print(f"{a[0]}, {a[1].split('@')[0]}, np {a[2]}: {len(data[a])} and {len(data[b])} runs, "
              + (f"DIFFERENT from {first['output']}: {bad}" if bad else
                 f"the outputs are identical; memory {data[a][0]['rss_mb']} -> {data[b][0]['rss_mb']} MB"))
    for case, config, n in missing:
        print("{}, {}, np {}: NO VALID RUNS of {}".format(case, config.split("@")[0], n, config.split("@")[1]))
    return 2 if missing else 1 if failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", nargs="+", choices=CASES, required=True)
    r.add_argument("--np", nargs="+", type=int, choices=range(1, len(MASK) + 1), required=True)
    r.add_argument("--config", nargs="+", choices=CONFIGS + MPJX, required=True)
    r.add_argument("--reps", type=int, required=True)
    r.add_argument("--jdk", choices=JDKS, default="17")
    r.add_argument("--build", nargs="+", metavar="LABEL=DIR", default=[])
    r.add_argument("--repo", type=Path, default=REPO, metavar="TREE")
    r.add_argument("--stop-after-step", type=int, metavar="S")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_run)
    q = sub.add_parser("report")
    q.add_argument("--skip-steps", type=int)
    q.set_defaults(func=cmd_report)
    g = sub.add_parser("scaling")
    g.set_defaults(func=cmd_scaling)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True, metavar="LABEL")
    c.add_argument("--new", required=True, metavar="LABEL")
    c.add_argument("--column", choices=COLUMNS, required=True)
    c.set_defaults(func=cmd_compare)
    for s in (r, q, g, c):
        s.add_argument("--campaign", required=True)
    try:
        args = p.parse_args(argv)
        if not re.fullmatch(r"[\w.-]+", args.campaign):
            raise ValueError("--campaign: letters, digits, _ . - only")
        return 2 if no_work() else args.func(args)
    except SystemExit as e:
        return 2 if e.code else 0
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        print(f"error: {e!r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
