#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds the C toolchain needed by the Gadget-2 reference and by N-GenIC:
# GSL 2.8 and FFTW 2.1.5 (MPI, double precision, type-prefixed libraries).
# Idempotent: a library already installed is not rebuilt.
# Usage: source tools/env.sh && tools/gadget2-ref/toolchain.sh
set -euo pipefail

: "${JGNG_WORK:?source tools/env.sh first}"
SRC=$JGNG_WORK/src
OPT=$JGNG_WORK/opt
JOBS=${JOBS:-16}

fetch() { # url
    local f; f=$SRC/$(basename "$1")
    [[ -f $f ]] || curl -sSfL -o "$f" "$1"
}

check_sha() { # file sha256
    echo "$2  $SRC/$1" | sha256sum -c --quiet -
}

mkdir -p "$SRC" "$OPT"

fetch https://wwwmpa.mpa-garching.mpg.de/gadget/gadget-2.0.7.tar.gz
fetch https://www.fftw.org/fftw-2.1.5.tar.gz
fetch https://ftp.gnu.org/gnu/gsl/gsl-2.8.tar.gz
check_sha gadget-2.0.7.tar.gz 8e321110b9fb2d05819f9cfcbffda19f56bb77c7cdd1ca21139b81b1fca4e3ed
check_sha fftw-2.1.5.tar.gz   f8057fae1c7df8b99116783ef3e94a6a44518d49c72e2e630c24b689c6022630
check_sha gsl-2.8.tar.gz      6a99eeed15632c6354895b1dd542ed5a855c0f15d9ad1326c6fe2b2c9e423190

[[ -d $SRC/Gadget-2.0.7 ]] || tar xzf "$SRC/gadget-2.0.7.tar.gz" -C "$SRC"

if [[ ! -f $GSL_HOME/include/gsl/gsl_integration.h ]]; then
    rm -rf "$SRC/gsl-2.8" && tar xzf "$SRC/gsl-2.8.tar.gz" -C "$SRC"
    (cd "$SRC/gsl-2.8" && ./configure --prefix="$GSL_HOME" && make -j"$JOBS" && make install)
fi

if [[ ! -f $FFTW2_HOME/lib/libdrfftw_mpi.a ]]; then
    rm -rf "$SRC/fftw-2.1.5" && tar xzf "$SRC/fftw-2.1.5.tar.gz" -C "$SRC"
    # FFTW2_CFLAGS: extra flags for old C code with recent compilers (see README.md).
    (cd "$SRC/fftw-2.1.5" &&
        ./configure --prefix="$FFTW2_HOME" --enable-mpi --enable-type-prefix --disable-fortran \
            CC=mpicc MPICC=mpicc CFLAGS="-O3 ${FFTW2_CFLAGS:-}" &&
        make -j"$JOBS" && make install)
fi

echo "toolchain ready: GSL=$GSL_HOME FFTW2=$FFTW2_HOME"
