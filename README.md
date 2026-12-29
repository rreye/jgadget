# jgadget

A Java implementation of [Gadget-2](https://wwwmpa.mpa-garching.mpg.de/gadget/),
the parallel cosmological N-body/SPH code (TreePM gravity + entropy-conserving
SPH), written against the **mpiJava 1.2** API. It is built to study the
performance of Java in HPC and to evaluate Java message-passing libraries such
as [FastMPJ](https://github.com/UDC-GAC/fastmpj) on a realistic application.

It reads the parameter files, the initial conditions and the snapshots of
Gadget-2, and writes snapshots and logs in the same formats. The options that
Gadget-2 fixes when it is compiled are read from a file at run time.

## Requirements

- Linux and a JDK, version 17 or later (tried with 17 and 25)
- Maven 3.6 or later
- A Java message-passing library that implements the **mpiJava 1.2 API**
  (package `mpi`), such as [FastMPJ](https://github.com/UDC-GAC/fastmpj),
  [MPJ Express](https://mpjexpress.sourceforge.net/) or the original mpiJava.
  jgadget has been run with FastMPJ 2.0.1 and with MPJ Express 0.44. Other Java
  bindings of MPI with a different API, such as those of Open MPI, are not
  compatible
- Python 3 with `venv`, only to read the snapshots with the tools of this
  repository

The rest of this document uses [FastMPJ
2.0.1](https://github.com/UDC-GAC/fastmpj/releases/tag/v2.0.1). With another
library, install its jar in the same way, and run the class
`es.udc.gac.jgadget.app.Main` with its own launcher instead of `bin/jgadget`.

## Building

All the commands are run from the root of the repository, unless the text says
otherwise.

```sh
git clone https://github.com/rreye/jgadget.git
cd jgadget
```

Download FastMPJ next to it and set `FMPJ_HOME`, which jgadget needs in every
shell where it runs:

```sh
curl -fL -o ../fastmpj-2.0.1-bin.tar.gz https://github.com/UDC-GAC/fastmpj/releases/download/v2.0.1/fastmpj-2.0.1-bin.tar.gz
tar xzf ../fastmpj-2.0.1-bin.tar.gz -C ..
export FMPJ_HOME=$(realpath ../fastmpj-2.0.1)
```

Its `mpj.jar` is not on Maven Central. Install it once in your local Maven
repository, and compile:

```sh
mvn install:install-file -Dfile="$FMPJ_HOME/lib/mpj.jar" \
    -DgroupId=es.udc.gac -DartifactId=fastmpj-mpj \
    -Dversion=2.0.1 -Dpackaging=jar
mvn -q compile
```

The tests are optional. The first command runs the unit tests; the second one
runs them again and adds the integration tests, which start FastMPJ:

```sh
mvn test
mvn -Pit verify
```

## First example

The collapse of a sphere of gas, with 4 processes:

```sh
bin/jgadget 4 examples/gassphere.param
```

The run creates `output/gassphere/` and writes there:

- `snapshot_000` to `snapshot_015`: the particles every 0.2 units of time, from
  t = 0 to t = 3, in the binary format 1 of Gadget-2.
- `info.txt` (the steps), `energy.txt` (the energies), `timings.txt` and
  `cpu.txt` (the time spent in each part): the logs of Gadget-2.
- `parameters-usedvalues`: the parameters that were read.
- `restart.0` to `restart.3`: the state of each process, to
  [resume the run](#stopping-and-restarting).

There is no message at the end: the last step in `info.txt` is 885, at time 3.
Running the command again overwrites the files.

[`tools/pygadget`](tools/pygadget/README.md) reads the snapshots from Python 3.
It needs `numpy`; this installs it, and `pytest`, in a virtual environment:

```sh
python3 -m venv tools/pygadget/.venv
tools/pygadget/.venv/bin/pip install -r tools/pygadget/requirements.txt
```

This looks at the start of the run, the collapse and the end:

```sh
PYTHONPATH=tools/pygadget tools/pygadget/.venv/bin/python - <<'EOF'
from pygadget import snapshot
for n in (0, 5, 15):
    header, blocks = snapshot.read(f"output/gassphere/snapshot_{n:03d}")
    print(f"t = {header['time']:.1f}  particles {len(blocks['ID'])}  largest density {blocks['RHO'].max():.1f}"
          f"  mean internal energy {blocks['U'].mean():.3f}")
EOF
```

It prints:

```
t = 0.0  particles 1472  largest density 2.5  mean internal energy 0.050
t = 1.0  particles 1472  largest density 83.6  mean internal energy 0.927
t = 3.0  particles 1472  largest density 42.1  mean internal energy 0.513
```

The tests of the Python tools, also optional, use the same environment:

```sh
(cd tools/pygadget && .venv/bin/python -m pytest -q)
tools/pygadget/.venv/bin/python -m pytest -q tools/bench/tests
```

## The other examples

They are the other three cases of the Gadget-2 distribution. Each one has its
build options in a `.config` file, and writes in `output/<case>/`.

`galaxy`, the collision of two disc galaxies, 60 000 particles, only gravity:

```sh
bin/jgadget 4 examples/galaxy.param --config examples/galaxy.config
```

`lcdm_gas`, a periodic cosmological box, 32³ particles of gas and 32³ of dark
matter:

```sh
bin/jgadget 4 examples/lcdm_gas.param --config examples/lcdm_gas.config
```

`cluster`, the formation of a cluster of galaxies, 276 498 particles, only
gravity. Its initial conditions (8 MB) are not in this repository; they come
with Gadget-2 (22 MB):

```sh
mkdir -p examples/ics
curl -fL -o examples/ics/gadget-2.0.7.tar.gz https://wwwmpa.mpa-garching.mpg.de/gadget/gadget-2.0.7.tar.gz
echo "8e321110b9fb2d05819f9cfcbffda19f56bb77c7cdd1ca21139b81b1fca4e3ed  examples/ics/gadget-2.0.7.tar.gz" | sha256sum -c
tar xzf examples/ics/gadget-2.0.7.tar.gz -C examples/ics --strip-components=2 Gadget-2.0.7/ICs/cluster_littleendian.dat
JGADGET_JVM_OPTS=-Xmx4g bin/jgadget 4 examples/cluster.param --config examples/cluster.config
```

To compare it with your own Gadget-2, compile that with `ENLARGEREGION=1.2` too,
as in `examples/cluster.config`. Its own options for this case do not have it, and
it stops in the first steps because a particle `lies outside PM mesh`.

On the desktop machine of [`docs/benchmarks.md`](docs/benchmarks.md) (Intel Core
i7-12700), `gassphere` takes about 5 seconds with 4 processes, `lcdm_gas` half a
minute and `galaxy` between 2 and 3 minutes; `cluster` takes about 24 minutes
with 1 process and 5 with 8. Do not use more processes than cores.

## Running

```sh
bin/jgadget <np> <parameter file> [RestartFlag] [--config <file>]
```

`<np>` is the number of processes. The parameter file is that of Gadget-2, whose
user guide (`Documentation/users-guide.pdf` in its distribution) explains it.
Relative paths in it start at the directory where the command is run.

Two environment variables may be needed:

- `JGADGET_DEV`: the communication device of FastMPJ. With `smdev`, the default,
  the processes are threads of one JVM. With `niodev` each process is a JVM and
  they communicate through sockets. jgadget has only been run on a single
  machine.
- `JGADGET_JVM_OPTS`: options for the JVM. The main use is the size of the heap,
  which by default is at most a quarter of the memory of the machine. If a run
  ends with `OutOfMemoryError`, give it more. `-Xmx4g` was enough for `cluster`
  with 4 processes and `smdev`. With `niodev` the value is for each process.

### Build options

The file of `--config` has one option per line, and `#` starts a comment. The
names are those of the Makefile of Gadget-2:

| Option | Meaning |
|---|---|
| `PERIODIC` | periodic box, of side `BoxSize`; needs `PeriodicBoundariesOn 1` |
| `PMGRID=<n>` | TreePM: the long-range gravity is computed on a mesh of n³ cells ((2n)³ if the box is not periodic) |
| `ENLARGEREGION=<x>` | without `PERIODIC`, multiplies the side of the region that the mesh covers |
| `UNEQUALSOFTENINGS` | the types of particle have different softening lengths |
| `COMPUTE_POTENTIAL_ENERGY` | writes the potential energy in `energy.txt` |

`PEANOHILBERT`, `WALLCLOCK`, `SYNCHRONIZATION`, `DOUBLEPRECISION` and
`DOUBLEPRECISION_FFTW` are accepted and change nothing: jgadget always works as
if they were set. Any other option stops the run with a message.

## Limits

jgadget stops with a message in these cases:

- `PMGRID` is not a power of 2, or is smaller than 8.
- `PERIODIC` without `PMGRID`.
- `PERIODIC` without gas particles.
- `PMGRID` with gas, if the box is not periodic.
- `PMGRID` with `COMPUTE_POTENTIAL_ENERGY`.
- `ICFormat` or `SnapFormat` 3: there is no HDF5, only the binary formats 1
  and 2. `SnapFormat` is not checked until the first snapshot is written; all the
  others are checked at the start.

## Validation

The four examples were run to the end with 1, 2, 3, 4 and 8 processes and
compared with the C code, Gadget-2.0.7. The limits for the differences come
mostly from how much the results of Gadget-2 itself change with the number of
processes, except in `galaxy`, where they are fixed values. The reference is the
run of C with 1 process, except in `galaxy`, where it is the one with the same
number of processes. All these runs are within the limits:

- `gassphere`: the snapshots up to t = 0.4 are identical to those of C, byte by
  byte. The energies of the whole run and the radial profiles at t = 1, 2 and 3
  are within the limits. Single particles are not judged after t = 0.4, because
  the runs of C with 1 and 4 processes soon separate from each other: their
  snapshots are different from t = 0.8 on.
- `galaxy`: the particles in steps 1, 2, 5 and 10 and the variation of the total
  energy in the whole run are within the limits. In the runs of the benchmarks,
  with 1, 2, 4 and 8 processes, the eight snapshots are identical to those of C,
  byte by byte.
- `lcdm_gas`: the particles in the six snapshots, the energies, the power
  spectrum and the mass function of haloes are within the limits. At the end of
  the run (a = 1), the largest differences in velocity, internal energy, density
  and smoothing length are not judged, because the runs of C differ too much
  from each other there.
- `cluster`: the kinetic energies and the profiles of mass and velocity
  dispersion are within the limits. Single particles are not judged, because
  in this case rounding differences grow until they are large, also between two
  runs of C.

The large case of the benchmarks, `lcdm_gas_l`, was compared only in steps 1, 2,
5 and 10, with 1 and 8 processes in both codes. The median and the 99th
percentile of the differences between particles are within the limits, but some
of the largest differences are not.

The runs of the four examples used `smdev` and a development version of FastMPJ
earlier than 2.0.1. The runs of the benchmarks, with FastMPJ 2.0.1 and one later
fix, gave identical snapshots in `lcdm_gas` and `cluster`; in `gassphere` and
`galaxy` they differ from the first ones by about 1e-6 at most, in relative terms.
The scripts of these comparisons are not in this repository.

## Stopping and restarting

A run is launched with `bin/jgadget <np> <parameter file> [RestartFlag]`, plus
`--config <file>` if it has build options (`FMPJ_HOME` must be set). Without a
`RestartFlag`, or with 0, it starts from the initial conditions.

### Stopping

There are two ways to stop a run so that it can go on later. Both take effect
at the end of a step: every process writes its restart file
(`<RestartFile>.<process>` in `OutputDir`, below `restart.N`) and the run ends
without a final snapshot.

- **By hand**: create a file called `stop` in `OutputDir`. The run removes it
  and says `stop file found. stopping.`
- **By time**: the run stops when it has used more than 85 % of `TimeLimitCPU`,
  in seconds of wall-clock time of this job. It then also creates a file `cont`
  in `OutputDir`, for job scripts to see that the run has to go on, and with
  `ResubmitOn` set to 1 it runs `ResubmitCommand`. If the command fails, its
  exit code is printed, but that of the run is still 0.

The restart files are also written every `CpuTimeBetRestartFile` seconds and at
the end of the run. The previous ones are kept as `restart.N.bak`.

### Resuming: `RestartFlag 1`

```sh
bin/jgadget 4 run.param 1
```

The run goes on from its restart files and appends to its logs. It needs the
same number of processes and the same build options as the run that wrote them.
Only some parameters are taken from the parameter file, such as `TimeMax` (which
can grow, not shrink), `TimeLimitCPU`, `TimeBetSnapshot`, `MaxSizeTimestep`,
`ErrTolForceAcc` and `PartAllocFactor`. The others keep their saved values; if
the file has another value for one of them, the run says that it is ignored.

### Starting from a snapshot: `RestartFlag 2`

```sh
bin/jgadget 8 run.param 2
```

`InitCondFile` must name the snapshot (without the final `.0`, `.1`... if it is
split into several files) and `ICFormat` its format. This is a new run, not an
exact continuation of the old one: a snapshot holds less than the restart files,
and the steps are counted from 0 again.

- The number of processes can be any. With a snapshot in several files, a process
  may have to read a whole file, as in Gadget-2: if the run stops with
  `too many particles`, increase `PartAllocFactor`.
- It begins at the time in the header of the snapshot, which must be before
  `TimeMax`. The `TimeBegin` of the parameter file is not used.
- Its first snapshot has the number in the last three characters of
  `InitCondFile` plus one: after `snapshot_005` comes `snapshot_006`. Files with
  those names in `OutputDir` are overwritten.
- If the snapshot was written at one of the output times, the run may write it
  again at once, almost identical, with the next number. The later ones are then
  numbered one higher than in the old run.
- It appends to the logs that it finds in `OutputDir`.

### If a job dies while it writes the restart files

Every process first writes `restart.N.tmp`. Only when all of them are complete
is each `restart.N` renamed to `restart.N.bak` and each `restart.N.tmp` to
`restart.N`. A job that dies before the renames leaves the previous files whole:
resume as usual. If it dies between them, or while it undoes them because one
has failed, `RestartFlag 1` is refused when a file is missing or is of another
step. Then, in `OutputDir` (the commands assume that `RestartFile` is
`restart`):

1. Keep a copy of all the files, and rename every `restart.N.tmp` that there is
   to `restart.N`. If there is a `restart-copy` from an earlier recovery, rename
   it first, or use another name here and in step 3. Never remove it: it may hold
   the only previous file of some process. If the command fails, do not go on
   until you have solved the cause:

   ```sh
   mkdir restart-copy && cp -p restart.* restart-copy/ &&
   for f in restart.*.tmp; do
       if [ -e "$f" ]; then mv "$f" "${f%.tmp}"; fi
   done
   ```

2. Resume with `RestartFlag 1`. If the run starts, it goes on from the new files
   and there is nothing else to do.
3. If it is refused because a file is missing, incomplete (`truncated` or
   `damaged`) or of another step, go back to the copy and use the `.bak` file of
   each process that has no `restart.N`. The command deletes nothing if the copy
   is not there:

   ```sh
   ls restart-copy/restart.* && rm -f restart.* && cp -p restart-copy/restart.* . &&
   for f in restart.*.bak; do
       if [ -e "$f" ] && [ ! -e "${f%.bak}" ]; then cp -p "$f" "${f%.bak}"; fi
   done
   ```

4. Resume with `RestartFlag 1`: the run goes on from the previous files. If it is
   refused because two files are of different steps, one of them is still a new
   one. The message names a process and compares its file with that of process
   (task) 0:

   ```
   task 1: the restart file restart.1 is of step 2, not consistent with the one on task 0, of step 4
   ```

   Replace the file of the later step, which can be that of process 0 (as here),
   by its `.bak`, with the number of that process as `N`:

   ```sh
   cp -p restart.N.bak restart.N
   ```

   Resume again, and repeat this step while the run is refused for this reason:
   each message shows only one pair. Leave the files of the earlier step alone:
   their `.bak` can be older still.

   If the files are of two different runs (one started with `RestartFlag` 0 or 2
   in the `OutputDir` of another), the later step does not tell which file is the
   new one: compare their dates (`ls -l`) and replace the newer one.

A run can also end with the message `could not move back the previous restart
file`, which says where that file is: solve the cause that it gives and, if
`RestartFlag 1` is then refused, follow these same steps.

## Performance

These are times of jgadget divided by those of the C code with the same number of
processes. With `smdev`, the largest case (`lcdm_gas_l`) takes 0.99 to 1.02, and
`cluster` 1.21 with 1 process and 1.05 with 8. Small cases are slower when there
are many processes: the smallest one, `gassphere`, takes 2.21 with 8 processes and
`smdev`, and 2.71 with `niodev`. Java also needs much more memory.

jgadget gives the same results on MPJ Express 0.44. With 1 process it takes the
same time as on FastMPJ, within 2 %; with 8, between 5 and 39 % more, and most in
the smallest case.
[`docs/benchmarks.md`](docs/benchmarks.md) has all the results and says how they
were measured.

## Citing

If you use jgadget in your research, cite it with the data of
[`CITATION.cff`](CITATION.cff), and cite also the article of Gadget-2 (see
Credits).

## Credits

- **Gadget-2**: V. Springel, *The cosmological simulation code GADGET-2*,
  MNRAS 364, 1105 (2005),
  [doi:10.1111/j.1365-2966.2005.09655.x](https://doi.org/10.1111/j.1365-2966.2005.09655.x).
  jgadget ports its algorithms; see `NOTICE.md`.
- **JGadget**: A. Shafi and B. Carpenter's earlier Java port of Gadget-2 (2006)
  is acknowledged as prior work. jgadget does not reuse its code. See also
  M. Baker, B. Carpenter and A. Shafi, *MPJ Express Meets Gadget: Towards a Java
  Code for Cosmological Simulations*, EuroPVM/MPI 2006, 358-365,
  [doi:10.1007/11846802_50](https://doi.org/10.1007/11846802_50).
- **FastMPJ**: Java message-passing library (mpiJava 1.2 API) used to run
  jgadget. R. R. Expósito et al., *FastMPJ: a scalable and efficient Java
  message-passing library*, Cluster Computing 17, 1031 (2014),
  [doi:10.1007/s10586-014-0345-4](https://doi.org/10.1007/s10586-014-0345-4).

## License

GNU General Public License v3.0 or later. See `LICENSE` and `NOTICE.md`.
