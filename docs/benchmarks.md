# Performance against Gadget-2

jgadget and the original Gadget-2.0.7 (C) run the same problems, with the same parameters and number of tasks, on one
desktop machine. The first results do not have a later fix of jgadget, which is measured apart, in
[Slow runs of `smdev`, and their fix](#slow-runs-of-smdev-and-their-fix). jgadget on MPJ Express, another Java message-passing
library, is measured in [FastMPJ and MPJ Express](#fastmpj-and-mpj-express).

- **The largest run is close to C.** The 2 × 64³ cosmological run with gas takes 1.00 to 1.06 times the time of C with any
  number of tasks. The `cluster` example takes 1.20 times with 1 task and 1.06 to 1.12 times with 8. With the fix, `smdev` goes from 1.12
  to 1.05 in `cluster` with 8 tasks, and takes 0.99 to 1.02 times the time of C in the cosmological run.
- **Small cases lose ground as tasks are added.** With 8 tasks: 1.24 to 1.25 times C in `galaxy`, 1.32 to 1.51 in `lcdm_gas`
  and 2.21 to 2.71 in `gassphere`.
- **Java needs much more memory:** 7 to 12 GB with 8 tasks in the two largest cases, where C needs about 1 GB.

| Case | Particles | Physics |
|---|---|---|
| `gassphere` | 1472 | gas and gravity |
| `lcdm_gas` | 2 × 32³ | gas and gravity in a periodic cosmological box |
| `galaxy` | 60 000 | gravity |
| `cluster` | 276 498 | gravity, cosmological |
| `lcdm_gas_l` | 2 × 64³ | as `lcdm_gas`, in 8 times the volume |

## Results

Total wall-clock time in seconds, as each code writes it in its file `cpu.txt`, start-up and JIT compilation included. Median of 5 runs (`gassphere`, `lcdm_gas`) or 3.
`smdev` runs every task as a thread of one JVM; `niodev` runs one JVM per task and communicates through sockets.
The mark (=) means that the ranges of the two codes overlap, so no difference is claimed.

| Case | Tasks | C | `smdev` | `niodev` | `smdev` / C | `niodev` / C |
|---|---|---|---|---|---|---|
| `gassphere` | 1 | 9.45 | 11.26 | 12.68 | 1.19 | 1.34 |
| | 2 | 5.54 | 7.27 | 9.89 | 1.31 | 1.79 |
| | 4 | 3.76 | 5.33 | 8.80 | 1.42 | 2.34 |
| | 8 | 3.80 | 8.40 | 10.30 | 2.21 | 2.71 |
| `lcdm_gas` | 1 | 93.53 | 97.20 | 101.39 | 1.04 | 1.08 |
| | 2 | 50.43 | 54.29 | 58.46 | 1.08 | 1.16 |
| | 4 | 31.08 | 33.93 | 39.02 | 1.09 | 1.26 |
| | 8 | 19.26 | 25.44 | 29.01 | 1.32 | 1.51 |
| `galaxy` | 1 | 327.18 | 331.04 | 360.44 | 1.01 (=) | 1.10 |
| | 2 | 205.39 | 220.01 | 226.91 | 1.07 | 1.10 |
| | 4 | 124.37 | 138.55 | 145.43 | 1.11 | 1.17 |
| | 8 | 82.12 | 101.86 | 102.66 | 1.24 | 1.25 |
| `cluster` | 1 | 1182.39 | 1422.73 | 1423.52 | 1.20 | 1.20 |
| | 8 | 285.65 | 320.93 | 301.62 | 1.12 | 1.06 |
| `lcdm_gas_l` | 1 | 1004.93 | 1030.41 | 1038.40 | 1.03 | 1.03 |
| | 2 | 571.85 | 603.84 | 594.07 | 1.06 | 1.04 |
| | 4 | 356.53 | 360.11 | 367.36 | 1.01 (=) | 1.03 (=) |
| | 8 | 222.80 | 223.11 | 226.94 | 1.00 (=) | 1.02 |

Speed-up with 8 tasks over 1 task of the same configuration:

| Case | C | `smdev` | `niodev` |
|---|---|---|---|
| `gassphere` | 2.49 | 1.34 | 1.23 |
| `lcdm_gas` | 4.86 | 3.82 | 3.50 |
| `galaxy` | 3.98 | 3.25 | 3.51 |
| `cluster` | 4.14 | 4.43 | 4.72 |
| `lcdm_gas_l` | 4.51 | 4.62 | 4.58 |

- **Where the time goes** (`smdev`). In `cluster` with 1 task, the tree walk is 89 % of the difference. In `galaxy` with 8, it is the tree
  walk and the imbalance between tasks.
- **Java 25** (`smdev`) gives the same output. Against Java 17 it takes 4.6 % less time in `galaxy` with 1 task and 13.5 % less with 8, and
  2.9 % less in `lcdm_gas_l` with 8 (216.55 s, 0.97 times C), but 2.7 % more in `lcdm_gas` with 8. In `cluster`, and in `lcdm_gas_l` with
  1 task, there is no clear difference. With the fix in both, the two largest cases give the same picture: 2.1 % less in `lcdm_gas_l` with 8
  (215.37 s, 0.97 times C), and no clear difference in the others.
- **C with `-march=native`**, only tried in `lcdm_gas`, takes 0.7 % less time with 1 task; with 8 there is no clear difference.
- **Restart files.** With 2 × 128³ particles and 8 tasks, `smdev` writes 1.1 GB in 0.47 s plus 0.27 s waiting for the disk, and reads them
  in 0.85 s (`niodev`: 0.55, 0.27 and 0.95 s). C writes 1.3 GB in 0.33 s, without waiting for the disk, and reads them in 0.47 s.

Largest resident memory, in MB. In Java it shows how much of the heap was touched, not how much is needed:

| Case | Tasks | C | `smdev` | `niodev` |
|---|---|---|---|---|
| `cluster` | 1 | 562 | 5059 | 1167 |
| | 8 | 891 | 7086 | 12372 |
| `lcdm_gas_l` | 1 | 637 | 3155 | 1302 |
| | 8 | 1169 | 7955 | 10999 |

## Slow runs of `smdev`, and their fix

In the table above, the particle-mesh part of some `smdev` runs suddenly became 1.3 to 1.6 times slower after 20 to 110 seconds, and stayed
so: 6 of the 9 runs of `cluster` with 8 tasks and of `lcdm_gas_l` with 2 and 4. The FFT kept its buffers, hundreds of small arrays,
during the whole run. In `smdev` all the tasks share one heap, and a garbage collection could leave the arrays of a task mixed with those of
others. With the fix, each transform allocates them again. None of the 18 runs of the two largest cases made with it, with `smdev`
and more than one task, has slowed down, and the output is the same.

Total in seconds, median and range of 3 runs of `smdev` with Java 17:

| Case | Tasks | Before | With the fix | Before / C | With the fix / C |
|---|---|---|---|---|---|
| `cluster` | 1 | 1422.73 (1410.44 to 1423.77) | 1427.04 (1423.55 to 1433.30) | 1.20 | 1.21 |
| | 8 | 320.93 (298.64 to 327.65) | 298.60 (297.82 to 299.72) | 1.12 | 1.05 |
| `lcdm_gas_l` | 1 | 1030.41 (1025.71 to 1033.73) | 1026.36 (1024.89 to 1028.15) | 1.03 | 1.02 |
| | 2 | 603.84 (580.15 to 614.52) | 576.66 (574.22 to 580.23) | 1.06 | 1.01 |
| | 4 | 360.11 (355.32 to 363.69) | 354.74 (348.56 to 356.30) | 1.01 (=) | 0.99 (=) |
| | 8 | 223.11 (220.60 to 223.58) | 219.94 (219.27 to 222.38) | 1.00 (=) | 0.99 |

The ranges before and after overlap, because some of the old runs did not slow down: the fix avoids the slow runs, it does not make the
good ones much faster. In `lcdm_gas_l` with 2 and 8 tasks the ranges of Java and C are less than 1 % apart, so that difference is not claimed either.

The fix makes no clear difference where no run slowed down: `niodev` in the two largest cases, Java 25 in those cases with 1 and 8 tasks,
and `lcdm_gas` with 1 and 8 tasks and either device. `gassphere` and `galaxy` do not use the FFT. With the fix, `niodev` takes 3.5 to 4.4 % more
time than `smdev` in `lcdm_gas_l` with 2, 4 and 8 tasks; in `cluster` there is no clear difference between them. The fix was not measured in
`lcdm_gas` with 2 and 4 tasks, nor with Java 25 in that case.

## FastMPJ and MPJ Express

jgadget also runs on [MPJ Express](https://mpjexpress.sourceforge.net/) 0.44, without changes. Its `multicore` device runs every
task as a thread of one JVM, as `smdev` does, and its `niodev` runs one JVM per task, as the `niodev` of FastMPJ does. Both
libraries were measured with 1 and 8 tasks, with the fix of the section above, so the times of FastMPJ here are not those of the
first table. C was not run again: its column repeats the first table.

Total in seconds, median of 5 runs (`gassphere`, `lcdm_gas`) or 3:

| Case | Tasks | C | FastMPJ `smdev` | MPJ Express `multicore` | FastMPJ `niodev` | MPJ Express `niodev` |
|---|---|---|---|---|---|---|
| `gassphere` | 1 | 9.45 | 11.25 | 11.29 | 12.66 | 12.37 |
| | 8 | 3.80 | 8.42 | 11.70 | 10.26 | 13.78 |
| `lcdm_gas` | 1 | 93.53 | 97.71 | 97.19 | 101.19 | 101.83 |
| | 8 | 19.26 | 25.46 | 28.43 | 28.77 | 33.26 |
| `galaxy` | 1 | 327.18 | 339.21 | 339.33 | 359.79 | 357.08 |
| | 8 | 82.12 | 97.04 | 104.68 | 102.91 | 111.29 |
| `cluster` | 1 | 1182.39 | 1423.19 | 1432.55 | 1418.62 | 1417.93 |
| | 8 | 285.65 | 298.95 | 317.78 | 301.41 | 317.20 |
| `lcdm_gas_l` | 1 | 1004.93 | 1029.54 | 1023.71 | 1040.94 | 1040.92 |
| | 8 | 222.80 | 218.40 | 233.77 | 225.93 | 240.29 |

Time of MPJ Express divided by that of FastMPJ with the device of the same kind, and by that of C:

| Case | Tasks | `multicore` / `smdev` | `niodev` / `niodev` | `multicore` / C | MPJ Express `niodev` / C |
|---|---|---|---|---|---|
| `gassphere` | 1 | 1.00 (=) | 0.98 | 1.19 | 1.31 |
| | 8 | 1.39 | 1.34 | 3.08 | 3.63 |
| `lcdm_gas` | 1 | 0.99 (=) | 1.01 (=) | 1.04 | 1.09 |
| | 8 | 1.12 | 1.16 | 1.48 | 1.73 |
| `galaxy` | 1 | 1.00 (=) | 0.99 (=) | 1.04 (=) | 1.09 (=) |
| | 8 | 1.08 | 1.08 | 1.27 | 1.36 |
| `cluster` | 1 | 1.01 (=) | 1.00 (=) | 1.21 | 1.20 |
| | 8 | 1.06 | 1.05 | 1.11 | 1.11 |
| `lcdm_gas_l` | 1 | 0.99 (=) | 1.00 (=) | 1.02 | 1.04 |
| | 8 | 1.07 | 1.06 | 1.05 | 1.08 |

- **With 1 task the library makes almost no difference:** at most 2 %, and only the `niodev` of `gassphere` has ranges that do not overlap.
- **With 8 tasks FastMPJ is faster in every case,** with either device: by 34 to 39 % in `gassphere`, and by 5 to 16 % in the other
  four. With MPJ Express, `gassphere` is slower with 8 tasks than with 1.
- **Where the time goes.** In `cluster` and `lcdm_gas_l` with 8 tasks, the particle-mesh part is 72 to 80 % of the difference.
- **Memory** (median of the largest resident memory). With 8 tasks, `niodev` of MPJ Express uses more than that of FastMPJ: 9.2
  against 3.5 GB in `gassphere`, 13.2 against 4.1 in `lcdm_gas`, 11.5 against 8.8 in `galaxy` and 17.3 against 11.6 in
  `lcdm_gas_l`; in `cluster` they are close, 12.7 and 12.5. The two thread devices are close too, except in `gassphere` (3.2
  against 2.4 GB) and `lcdm_gas` (3.4 against 3.9 GB).
- **Same results.** The snapshots and energies are identical, byte by byte, with both libraries and both devices, for the same
  number of tasks.

Conditions of these runs, besides those below:

- MPJ Express 0.44, its last release, as distributed. The same options of the JVM as with FastMPJ.
- MPJ Express cannot bind the tasks to cores, so `tools/bench/mpjexpress.py` does it, and a run in which the 8 tasks did not get
  8 different cores is discarded, as with FastMPJ. Its `niodev` uses a network namespace that only has the loopback interface.
- The two libraries alternated with 8 tasks. With 1 task, all the runs of MPJ Express were made before those of FastMPJ, except one
  of each case. The times of FastMPJ with 8 tasks overlap those of the sections above in all the cases.

## Conditions

- Intel Core i7-12700, 32 GB of DDR4-3200, Debian 13. At most 8 tasks, each bound to a P core of its own. Turbo on, governor
  `powersave`. Nothing else running; a run is discarded if other processes use more than half a CPU for 10 seconds.
- C: GCC 14.2 with `-O3`, Open MPI 5.0.7, FFTW 2.1.5, GSL 2.8.
- Java: Temurin 17.0.21.1 and FastMPJ 2.0.1 with one later fix of its main branch (#13, in `smdev`). G1 collector, with a fixed heap of 8 GB in
  `smdev` and of 2 GB per task in `niodev`. Java 25 is the OpenJDK package of Debian.
- FastMPJ 2.0.1 as released does not have that fix. The outputs checked with it (`gassphere` with 1 task and `lcdm_gas` with 4) are identical,
  but its times in `smdev` have not been measured.
- Both codes use double precision. The four examples are those of the Gadget-2 distribution, run to the end; `lcdm_gas_l` is `lcdm_gas` with 8 times
  the particles in 8 times the volume, from N-GenIC.
- The snapshots and energies are identical, byte by byte, in all the runs of the same program with the same number of tasks, `smdev` and
  `niodev` included.

## Limitations

- A single machine. `niodev` uses the loopback interface, so nothing here says how it behaves on a network.
- Three or five runs give a range, not a distribution.
- `lcdm_gas_l` was validated against C only in steps 1, 2, 5 and 10, with 1 and 8 tasks. The median and the 99th percentile of the
  differences between particles are within the limits set beforehand, but some of the largest differences are not.

## How to repeat it

`tools/bench/README.md` explains the tools. The cores of the i7-12700 (`MASK`) and the paths of the JDKs (`JDKS`) are constants of
`tools/bench/bench.py`: change them for another machine. `smdev-bind` and `niodev-bind` need `libjhwloc.so`, which is not in the binary
distribution of FastMPJ: [its documentation](https://github.com/UDC-GAC/fastmpj/blob/v2.0.1/docs/native-build.md) explains how to
build it. Python runs in the virtual environment of `tools/pygadget/README.md`. After copying `tools/env.example.sh` to `tools/env.sh`
and adjusting it:

```sh
source tools/env.sh
tools/gadget2-ref/toolchain.sh
for c in gassphere lcdm_gas galaxy cluster lcdm_gas_l lcdm_gas_xl; do tools/gadget2-ref/build.sh $c bench; done
for c in lcdm_gas_l lcdm_gas_xl; do tools/gadget2-ref/ngenic.sh $c; done
mvn -q compile
PY=tools/pygadget/.venv/bin/python
BIND="c-bind smdev-bind niodev-bind"
$PY tools/bench/bench.py run --campaign mine --case gassphere lcdm_gas --np 1 2 4 8 --config $BIND --reps 5
$PY tools/bench/bench.py run --campaign mine --case galaxy lcdm_gas_l --np 1 2 4 8 --config $BIND --reps 3
$PY tools/bench/bench.py run --campaign mine --case cluster --np 1 8 --config $BIND --reps 3
$PY tools/bench/bench.py scaling --campaign mine
$PY tools/bench/restart.py run --campaign mine-restart --case lcdm_gas_xl --np 8 --config $BIND --reps 3 --seconds 120
$PY tools/bench/restart.py report --campaign mine-restart
```

For MPJ Express, set `MPJ_HOME` in `tools/env.sh` and run:

```sh
MPJ="smdev-bind mpjx-multicore-bind niodev-bind mpjx-niodev-bind"
$PY tools/bench/bench.py run --campaign mine-mpj --case gassphere lcdm_gas --np 1 8 --config $MPJ --reps 5
$PY tools/bench/bench.py run --campaign mine-mpj --case galaxy cluster lcdm_gas_l --np 1 8 --config $MPJ --reps 3
$PY tools/bench/bench.py scaling --campaign mine-mpj
```

The runs against C take about 13 hours and those of the two libraries about 12.5, and the machine must be idle all the time.
