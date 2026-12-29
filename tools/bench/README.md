# Timing jgadget against Gadget-2 C

`bench.py` runs both codes on this machine, one run at a time, with the same parameter file, and reports medians, ranges and
ratios by column of `cpu.txt`. It does not compare the results of the two codes.

It needs `tools/env.sh` (copy `tools/env.example.sh` and adjust it), the virtual environment of `tools/pygadget/README.md` and what
`tools/gadget2-ref/README.md` needs to build Gadget-2.

```sh
source tools/env.sh
tools/gadget2-ref/toolchain.sh
PY=tools/pygadget/.venv/bin/python
for c in gassphere lcdm_gas galaxy cluster lcdm_gas_l; do tools/gadget2-ref/build.sh $c bench; done
FFTW2_HOME=$JGNG_WORK/opt/fftw-2.1.5-native FFTW2_CFLAGS=-march=native tools/gadget2-ref/toolchain.sh   # for c-native
tools/gadget2-ref/build.sh lcdm_gas native
tools/gadget2-ref/ngenic.sh lcdm_gas_l                                                 # initial conditions of the large case
mvn -q test-compile                                                                    # prof.py needs the test classes too
$PY tools/bench/bench.py run --campaign base --case lcdm_gas --np 1 8 --config c c-native smdev niodev --reps 5
$PY tools/bench/bench.py report --campaign base --skip-steps 50
$PY tools/bench/bench.py scaling --campaign base       # speed-up, efficiency and ratio to C with each np
```

- **Cores.** Everything runs under `taskset -c 0,2,4,6,8,10,12,14`: one CPU of each P core of the i7-12700, the same mask for
  every np and both codes. The threads of the JVM for the GC and the JIT are inside it too; C has nothing like them.
- **Binding.** The configurations `c-bind`, `c-native-bind`, `smdev-bind` and `niodev-bind` also bind each rank to a P core of its
  own (`mpirun --bind-to core`, `fmpjrun -cpu-bind core`). The rank may then use both CPUs of its core, although the mask has
  one. With `smdev` only the threads of the ranks are bound; with `niodev`, the whole JVM of each rank. FastMPJ needs
  `libjhwloc.so` for this, which is not in its binary distribution:
  [how to build it](https://github.com/UDC-GAC/fastmpj/blob/v2.0.1/docs/native-build.md).
- **MPJ Express.** `mpjx-multicore`, `mpjx-niodev` and the same with `-bind` run jgadget on MPJ Express instead of FastMPJ, with the
  same options for the JVM. They need `MPJ_HOME`. `mpjexpress.py` launches them: with `-bind` it binds the ranks, which MPJ Express
  cannot do (the threads of the ranks with `mpjx-multicore`, the whole JVM of each rank with `mpjx-niodev`), and it checks that the
  run reached the end, because MPJ Express returns 0 even if the program fails. The daemon that `niodev` needs takes orders from the
  network without a password, so it runs in a network namespace with only the loopback interface. This needs `unshare` and `ip`, and a
  kernel that allows user namespaces to normal users.
- **Free machine.** `run` waits until the machine is idle, and a run is invalid if other processes use more than half a CPU
  during 10 seconds. Virtual machines, browsers and builds must be stopped.
- **Interruptions.** Run the same command again: complete runs are kept, a broken one is set aside as `broken-r<i>-<k>`.
- **Mixing.** The report refuses runs of a configuration that do not have the same program, JVM options, JDK and message-passing library.
- Frequency and governor (`null` if the machine has no cpufreq), memory and CPU used by others are in the `run.json` of each run. The governor and turbo are not changed.
- `gassphere` runs with the memory factors that np = 8 needs, in both codes.

## Comparing two builds

```sh
git clone -q . $JGNG_WORK/java/after && (cd $JGNG_WORK/java/after && mvn -o -q compile)      # the same for "before"
$PY tools/bench/same.py run --repo $JGNG_WORK/java/after --out $JGNG_WORK/java/same/after     # about 6 minutes
$PY tools/bench/same.py compare $JGNG_WORK/java/same/before $JGNG_WORK/java/same/after
$PY tools/bench/bench.py run --campaign x --case lcdm_gas --np 1 8 --config smdev-bind --reps 3 \
    --build before=$JGNG_WORK/java/before after=$JGNG_WORK/java/after
$PY tools/bench/bench.py compare --campaign x --base before --new after --column pm
```

`same.py` runs the five cases with np 1 and 4 and compares the snapshots, the energies and a dump of the whole state byte by
byte; for a change that must not alter the arithmetic. `bench.py --build` interleaves the timings of several compiled trees;
`compare` says "better" or "worse" only when the ranges of the two builds do not touch, and fails if a total is worse, an
output differs or a configuration has runs of only one of the builds. `--stop-after-step` cuts the long cases.

## Restart files

```sh
$PY tools/bench/restart.py run --campaign r --case lcdm_gas_l --np 1 8 --config c-bind smdev-bind niodev-bind --reps 3 --seconds 30
$PY tools/bench/restart.py report --campaign r
```

Each repetition is a run that stops at `--seconds` and writes its restart files, and another one that reads them and does one
step. The times come from inotify, so neither code is changed. The files leave the page cache before they are read. When C closes
its files the data may still be in memory; jgadget waits for the disk, and that wait is in a column of its own, `closing`.

## Profiling

```sh
sudo sysctl kernel.perf_event_paranoid=1      # for ap, perf-record and perf-stat; restore the previous value afterwards
$PY tools/bench/prof.py run --campaign prof --case lcdm_gas --np 1 8 --config smdev-bind --tool ap jfr comm-barrier
$PY tools/bench/prof.py run --campaign prof --case cluster --np 1 --seconds 120 --config c-bind smdev-bind --tool perf-record perf-stat
```

`prof.py` runs one profiler at a time with the cores, parameters and checks of `bench.py`; `prof.py --help` lists the tools and
their files. It needs async-profiler 4.6 in `$JGNG_WORK/opt`. The counters are of little use for np > 1, because the ranks spin
while they wait. `perf report` looks for the compiled methods of Java in `/tmp/perf-<pid>.map`.

`JGADGET_MAIN=es.udc.gac.jgadget.comm.CommProfile JGADGET_CP=target/test-classes bin/jgadget <np> ...` runs jgadget and writes in
`commprof.<rank>.tsv` the calls, bytes, time and message sizes of each MPI operation, by calling class. With
`JGADGET_JVM_OPTS=-Djgadget.commprof.barrier=true` it separates the wait before the collectives.

Tests: `tools/pygadget/.venv/bin/python -m pytest -q tools/bench/tests`. Some of them are skipped on machines where the CPUs
0-1 and 2-3 are not the two of one core each, or without the CPUs 4 and 5.
