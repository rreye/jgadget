#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Runs one simulation with Gadget-2.
# Usage: source tools/env.sh &&
#   tools/gadget2-ref/run.sh <example> <variant> <np> [--timemax X] [--tag NAME] [--param Key=Value]... [--force]
# The parameter file is copied from the pristine distribution into the run
# directory and its paths are made absolute, so nothing is written next to the
# original files. Output: $JGNG_WORK/ref/runs/<example>/<variant>/np<np>[-<tag>]/
# An existing run directory is refused; --force deletes it and starts again.
set -euo pipefail

: "${JGNG_WORK:?source tools/env.sh first}"
example=${1:?example}; variant=${2:?variant}; np=${3:?np}; shift 3
timemax=""; tag=""; force=0; sedparams=()
while (( $# )); do
    case $1 in
        --timemax|--tag|--param)
            # A missing value must not swallow the next option.
            [[ $# -ge 2 && $2 != --* ]] || { echo "$1 needs a value" >&2; exit 2; } ;;
    esac
    case $1 in
        --timemax) timemax=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        --param) sedparams+=(-e "s#^(${2%%=*}[[:space:]]+)[^[:space:]]+#\\1${2#*=}#"); shift 2 ;;
        --force) force=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

exe=$JGNG_WORK/ref/build/$example-$variant/Gadget2
[[ -x $exe ]] || { echo "missing $exe (run build.sh)" >&2; exit 2; }
dist=$JGNG_WORK/src/Gadget-2.0.7
base=$example; ics=$dist/ICs/${example}_littleendian.dat
case $example in  # lcdm_gas in a larger box, with the initial conditions of ngenic.sh
    lcdm_gas_l) base=lcdm_gas; ics=$JGNG_WORK/ics/$example.dat; sedparams+=(-e 's#^(BoxSize[[:space:]]+)[^[:space:]]+#\1100000.0#') ;;
    lcdm_gas_xl) base=lcdm_gas; ics=$JGNG_WORK/ics/$example.dat; sedparams+=(-e 's#^(BoxSize[[:space:]]+)[^[:space:]]+#\1200000.0#') ;;
esac
run=$JGNG_WORK/ref/runs/$example/$variant/np$np${tag:+-$tag}
if [[ -e $run ]] && (( ! force )); then
    echo "$run exists: use another --tag, or --force to delete it" >&2; exit 2
fi

params=$(sed -E \
    -e "s#^(InitCondFile[[:space:]]+)[^[:space:]]+#\1$ics#" \
    -e "s#^(OutputDir[[:space:]]+)[^[:space:]]+#\1$run/output/#" \
    -e "s#^(OutputListFilename[[:space:]]+)[^[:space:]]+#\1$dist/Gadget2/parameterfiles/outputs_lcdm_gas.txt#" \
    "${sedparams[@]}" ${timemax:+-e "s#^(TimeMax[[:space:]]+)[^[:space:]]+#\1$timemax#"} \
    "$dist/Gadget2/parameterfiles/$base.param")
# Gadget-2 copies these paths unchecked into char[100] (allvars.h). With a longer one it can end with status 0 and no
# simulation. It adds the / that OutputDir lacks. This comes before --force deletes anything.
long=$(LC_ALL=C awk '$1 == "InitCondFile" || $1 == "OutputDir" || $1 == "OutputListFilename" {
    n = length($2) + ($1 == "OutputDir" && $2 !~ /\/$/)
    if (n > 99) printf "%s has %d characters and Gadget-2 holds 99 at most: %s\n", $1, n, $2
}' <<< "$params")
[[ -z $long ]] || { printf '%s\nuse a shorter JGNG_WORK or --tag\n' "$long" >&2; exit 2; }

rm -rf "$run"
mkdir -p "$run/output"
printf '%s\n' "$params" > "$run/$example.param"

# Default: no binding, so that several runs can share the machine.
cmd="mpirun ${MPIRUN_FLAGS:---bind-to none} -np $np $exe $example.param"
{
    echo "example=$example variant=$variant np=$np timemax=${timemax:-default}"
    echo "command=$cmd"
    echo "start=$(date -Is)"
} > "$run/run.meta"
t0=$(date +%s.%N)
set +e
(cd "$run" && $cmd > stdout.log 2>&1)
rc=$?
set -e
t1=$(date +%s.%N)
{
    echo "end=$(date -Is)"
    echo "exit=$rc"
    echo "wallclock_s=$(echo "$t1 - $t0" | bc)"
} >> "$run/run.meta"
echo "$run exit=$rc"
exit $rc
