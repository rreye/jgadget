#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds one executable of Gadget-2 from its unmodified sources.
# Usage: source tools/env.sh && tools/gadget2-ref/build.sh <example> <variant>
#   example: galaxy | gassphere | cluster | lcdm_gas | lcdm_gas_l | lcdm_gas_xl (the last two, from ngenic.sh: PMGRID 256)
#   variant: bench   example options + double precision
#            native  bench with -march=native, linked with an FFTW built in the same way (FFTW2_NATIVE_HOME)
# Deviation from the stock cluster.Makefile: cluster adds -DENLARGEREGION=1.2, because
# the non-periodic PM mesh is exactly the IC bounding box and the edge particle leaves it
# in the first steps (Gadget-2 stops with "lies outside PM mesh").
# Output: $JGNG_WORK/ref/build/<example>-<variant>/Gadget2
set -euo pipefail

: "${JGNG_WORK:?source tools/env.sh first}"
here=$(cd "$(dirname "$0")" && pwd)
example=${1:?example}
variant=${2:?variant}

case $example in
    galaxy)    opts="-DUNEQUALSOFTENINGS -DPEANOHILBERT -DWALLCLOCK -DSYNCHRONIZATION" ;;
    gassphere) opts="-DPEANOHILBERT -DWALLCLOCK -DSYNCHRONIZATION" ;;
    cluster)   opts="-DUNEQUALSOFTENINGS -DPEANOHILBERT -DWALLCLOCK -DPMGRID=128 -DENLARGEREGION=1.2 -DSYNCHRONIZATION" ;;
    lcdm_gas)  opts="-DPERIODIC -DPEANOHILBERT -DWALLCLOCK -DPMGRID=128 -DSYNCHRONIZATION" ;;
    lcdm_gas_l|lcdm_gas_xl) opts="-DPERIODIC -DPEANOHILBERT -DWALLCLOCK -DPMGRID=256 -DSYNCHRONIZATION" ;;
    *) echo "unknown example: $example" >&2; exit 2 ;;
esac
opts="$opts -DDOUBLEPRECISION -DDOUBLEPRECISION_FFTW"

case $variant in
    bench) ;;
    native)
        # FFTW 2.1.5 compiled with FFTW2_CFLAGS=-march=native by toolchain.sh (see README.md)
        export FFTW2_HOME=${FFTW2_NATIVE_HOME:-$JGNG_WORK/opt/fftw-2.1.5-native}
        [[ -f $FFTW2_HOME/lib/libdrfftw_mpi.a ]] || { echo "no FFTW in $FFTW2_HOME" >&2; exit 2; }
        GADGET2_CFLAGS="-march=native ${GADGET2_CFLAGS:-}" ;;
    *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac

src=$JGNG_WORK/src/Gadget-2.0.7/Gadget2
dir=$JGNG_WORK/ref/build/$example-$variant
rm -rf "$dir"
mkdir -p "$dir"
cp "$src"/*.c "$src"/*.h "$dir"/
cp "$here/Makefile.ref" "$dir/Makefile"
echo "$opts" > "$dir/OPTS"
make -s -C "$dir" -j"${JOBS:-16}" OPTS="$opts" EXTRA_CFLAGS="${GADGET2_CFLAGS:-}"
echo "built $dir/Gadget2"
