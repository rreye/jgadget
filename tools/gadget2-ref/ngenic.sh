#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Downloads and builds N-GenIC (V. Springel) and writes the initial conditions of the large cases:
# lcdm_gas with the same cosmology, mass resolution, softening and start, in a larger box.
# Usage: source tools/env.sh && tools/gadget2-ref/toolchain.sh && tools/gadget2-ref/ngenic.sh <lcdm_gas_l|lcdm_gas_xl>
#   lcdm_gas_l   2 x 64^3 particles, box 100 Mpc/h
#   lcdm_gas_xl  2 x 128^3 particles, box 200 Mpc/h
# Output: $JGNG_WORK/ics/<case>.dat (format 1, one file), with its parameter file and log. It runs on one process, so
# that there is one file. The sources stay in $JGNG_WORK: the distribution of N-GenIC has no license file.
set -euo pipefail

: "${JGNG_WORK:?source tools/env.sh first}"
case ${1:?case} in
    lcdm_gas_l) n=64 box=100000.0 ;;
    lcdm_gas_xl) n=128 box=200000.0 ;;
    *) echo "unknown case: $1" >&2; exit 2 ;;
esac
src=$JGNG_WORK/src ics=$JGNG_WORK/ics
exe=$src/N-GenIC/N-GenIC
if [[ ! -x $exe ]]; then
    [[ -f $src/n-genic.tar.gz ]] ||
        curl -sSfL -o "$src/n-genic.tar.gz" https://wwwmpa.mpa-garching.mpg.de/gadget/n-genic.tar.gz
    echo "dd79166676994bb81e78031194bfe59b759309cfafd03a943216fb448697b400  $src/n-genic.tar.gz" | sha256sum -c --quiet -
    tar xzf "$src/n-genic.tar.gz" -C "$src" --no-same-owner
    # NO64BITID: 32-bit IDs, those that Gadget-2 reads. SYSTYPE none: every path comes from here. save.c refers, with
    # PRODUCEGAS, to two variables of warm dark matter that no file declares: they are switched off.
    make -s -C "$src/N-GenIC" SYSTYPE=none CC=mpicc OPTIMIZE="-O3 -fcommon" \
        OPT="-DPRODUCEGAS -DNO64BITID -DWDM_On=0 -DWDM_Vtherm_On=0" MPICHLIB= \
        FFTW_INCL="-I$FFTW2_HOME/include" FFTW_LIBS="-L$FFTW2_HOME/lib" \
        GSL_INCL="-I$GSL_HOME/include" GSL_LIBS="-L$GSL_HOME/lib -Wl,-rpath,$GSL_HOME/lib"
fi

mkdir -p "$ics"
param=$ics/$1.param
[[ ! -e $ics/$1.dat ]] || { echo "$ics/$1.dat exists: delete it to generate it again" >&2; exit 2; }
# The glass file is a grid of 16^3 particles. Redshift 10 is TimeBegin of lcdm_gas.param.
cat > "$param" <<EOF
Nmesh            $n
Nsample          $n
Box              $box
FileBase         $1.dat
OutputDir        $ics
GlassFile        $src/N-GenIC/dummy_glass.dat
TileFac          $((n / 16))
Omega            0.3
OmegaLambda      0.7
OmegaBaryon      0.04
HubbleParam      0.7
Redshift         10
Sigma8           0.9
SphereMode       1
WhichSpectrum    0
FileWithInputSpectrum   none
InputSpectrum_UnitLength_in_cm  3.085678e24
ReNormalizeInputSpectrum   1
ShapeGamma       0.21
PrimordialIndex  1.0
Seed             123456
NumFilesWrittenInParallel 1
UnitLength_in_cm          3.085678e21
UnitMass_in_g             1.989e43
UnitVelocity_in_cm_per_s  1e5
EOF
(cd "$ics" && mpirun --bind-to none -np 1 "$exe" "$param" > "$1.log" 2>&1) || { tail "$ics/$1.log" >&2; exit 1; }
sha256sum "$ics/$1.dat"
