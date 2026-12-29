# Gadget-2 in C

Scripts that build the original Gadget-2.0.7 from its unmodified sources and run its examples, to time it
against jgadget (`tools/bench`) or to compare results. Everything they produce lives outside the repository,
under `$JGNG_WORK` (see `tools/env.example.sh`):

- `$JGNG_WORK/src`: tarballs and their sources
- `$JGNG_WORK/opt`: GSL and FFTW 2 installations
- `$JGNG_WORK/ref`: Gadget-2 builds and runs
- `$JGNG_WORK/ics`: initial conditions of the large cases

## Sources

`toolchain.sh` downloads them and checks their SHA-256:

| File | SHA-256 | Origin |
|---|---|---|
| `gadget-2.0.7.tar.gz` | `8e321110b9fb2d05819f9cfcbffda19f56bb77c7cdd1ca21139b81b1fca4e3ed` | https://wwwmpa.mpa-garching.mpg.de/gadget/ |
| `fftw-2.1.5.tar.gz` | `f8057fae1c7df8b99116783ef3e94a6a44518d49c72e2e630c24b689c6022630` | https://www.fftw.org/ |
| `gsl-2.8.tar.gz` | `6a99eeed15632c6354895b1dd542ed5a855c0f15d9ad1326c6fe2b2c9e423190` | https://ftp.gnu.org/gnu/gsl/ |

## Toolchain

```sh
source tools/env.sh
tools/gadget2-ref/toolchain.sh
```

Builds GSL 2.8 and FFTW 2.1.5 with `--enable-mpi --enable-type-prefix` (double
precision: `libdrfftw_mpi`, `libdfftw_mpi`, `libdrfftw`, `libdfftw`) with the
system `mpicc`, and `--disable-fortran`: with GCC 14 the Fortran MPI wrappers
fail to compile (`-Wint-conversion` is an error) and Gadget-2 does not use them.
FFTW 2's MPI code uses no MPI-1 functions removed in Open MPI 5.
Extra C flags for FFTW can be passed in `FFTW2_CFLAGS`.

The scripts need `make`, a C compiler with MPI (`mpicc`, `mpirun`), `curl` and `bc`. Tested with GCC 14.2.0 and
Open MPI 5.0.7 (Debian 13).

## Builds and runs

```sh
source tools/env.sh
tools/gadget2-ref/build.sh <example> <variant>
tools/gadget2-ref/run.sh <example> <variant> <np> [--timemax X] [--tag NAME] [--param Key=Value]... [--force]
```

The examples are `galaxy`, `gassphere`, `cluster` and `lcdm_gas`, those of the Gadget-2 distribution, and the
large cases below.

| Variant | Contents |
|---|---|
| `bench` | options of the example, double precision |
| `native` | `bench` with `-march=native`, linked with an FFTW built in the same way: `FFTW2_HOME=$JGNG_WORK/opt/fftw-2.1.5-native FFTW2_CFLAGS=-march=native tools/gadget2-ref/toolchain.sh` |

`build.sh` writes `$JGNG_WORK/ref/build/<example>-<variant>/`, and always deletes and rebuilds that directory. The
only change to the options of an example is `ENLARGEREGION=1.2` in `cluster`; `build.sh` says why.

`run.sh` writes `$JGNG_WORK/ref/runs/<example>/<variant>/np<np>[-<tag>]/`: the parameter file, `stdout.log`,
`run.meta` (command, exit status and wall-clock time) and `output/`. It refuses (exit status 2) to start in a
directory that already exists: use a new `--tag`, or `--force` to delete that directory and run again.

Gadget-2 holds at most 99 characters for each path, so `run.sh` refuses (exit status 2) the runs with a longer `InitCondFile`,
`OutputDir` or `OutputListFilename`: the path of `$JGNG_WORK` can have at most 38 characters, or fewer with a long `--tag`.

- `--timemax X` sets `TimeMax`. It changes the integer timeline (the time-step quantisation is relative to
  `TimeMax - TimeBegin`), so runs with different `TimeMax` cannot be compared step by step.
- `--param Key=Value` sets any other parameter that the file of the example has.
- `gassphere` with 4 processes stops with "maximum number N of tree-nodes reached" with the default
  `PartAllocFactor 1.5`: pass `--param PartAllocFactor=3`, which affects memory only.

## Large cases

`ngenic.sh lcdm_gas_l` and `ngenic.sh lcdm_gas_xl` download and build N-GenIC in `$JGNG_WORK/src` and write initial conditions in
`$JGNG_WORK/ics`. They are `lcdm_gas` in a larger box, with the same cosmology, particle masses, softening and start: 2 x 64^3 particles
in 100 Mpc/h and 2 x 128^3 in 200 Mpc/h, with `PMGRID` 256. `build.sh` and `run.sh` take both names as examples; the parameters are
those of `lcdm_gas.param` except `InitCondFile` and `BoxSize`.
