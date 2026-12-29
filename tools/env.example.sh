# SPDX-License-Identifier: GPL-3.0-or-later
# Copy to tools/env.sh (git-ignored) and adjust paths for your machine.
# Usage: source tools/env.sh
# Directory for the sources of Gadget-2 in C, its builds and all the runs, outside the repository; at most 38 characters.
export JGNG_WORK=$HOME/jgadget-work
export FMPJ_HOME=/opt/fastmpj-2.0.1
export MPJ_HOME=/opt/mpj-v0_44            # MPJ Express, only for the configurations mpjx-* of tools/bench
export FFTW2_HOME=$JGNG_WORK/opt/fftw-2.1.5
export GSL_HOME=$JGNG_WORK/opt/gsl-2.8
export PATH=$FMPJ_HOME/bin:$PATH
