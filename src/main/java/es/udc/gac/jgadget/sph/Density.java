// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (density.c: density), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.BunchSizes;
import es.udc.gac.jgadget.gravity.Exporter;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.PhysicalConstants;
import java.io.PrintStream;
import java.util.Locale;
import java.util.function.DoubleSupplier;

/**
 * Gadget-2's {@code density()}: SPH density, velocity divergence and curl, the {@code dhsml} correction factor
 * and the pressure of the active gas particles, with the iteration on the smoothing lengths that brings the
 * weighted neighbour number into {@code [DesNumNgb - MaxNumNgbDeviation, DesNumNgb + MaxNumNgbDeviation]}.
 *
 * <p>Each pass of the h iteration is one {@link Exporter#run} of the export/import machine of
 * {@code gravity_tree} with the 64-byte {@code densdata_in} and 56-byte {@code densdata_out} records
 * ({@link DensityCodec}); the local sums are assigned and the remote partials added afterwards in ascending
 * {@code ngrp}, as in C. A pass is followed by the final operations and the convergence test of every particle of
 * that pass, and a global count of the particles that must be repeated.
 *
 * <p>C marks a converged particle by making its {@code Ti_endstep} negative until the end of the call. Here a
 * private {@code boolean[]} of length {@code sphCapacity} does it; {@code tiEndStep} is never written, and
 * nothing else reads it during the iteration.
 *
 * <p>{@code pow} is {@link Math#pow} (not {@code StrictMath}), as everywhere in the port: the same results as the
 * C library on the tested platforms, not guaranteed bitwise across JVMs.
 *
 * <p>Not thread safe. The scratch, the export buffers and the marks are allocated in the constructor; the
 * neighbour search is allocated again only when {@link #compute} gets a different tree object.
 */
public final class Density {

    /** Message tag of the density requests ({@code TAG_DENS_A}, tags.h). */
    public static final int TAG_DENS_A = 35;
    /** Message tag of the density results ({@code TAG_DENS_B}, tags.h). */
    public static final int TAG_DENS_B = 36;
    /** Largest number of repeated passes before giving up ({@code MAXITER}, density.c). */
    public static final int MAXITER = 150;

    /** {@link #updateHsml} outcome: the particle is done for this call. */
    static final int CONVERGED = 0;
    /** {@link #updateHsml} outcome: the particle got a new {@code hsml} and is repeated. */
    static final int REPEAT = 1;
    /** {@link #updateHsml} outcome: {@code Left == Right == 0} ({@code endrun(8188)}). */
    static final int NO_BRACKET = 2;

    static final String FAIL_MESSAGE = "failed to converge in neighbour iteration in density()";
    static final String NO_BRACKET_MESSAGE = "neighbour iteration: no bracket (endrun 8188)";

    private final Communicator c;
    private final Particles particles;
    private final double desNumNgb;
    private final double maxNumNgbDeviation;
    private final DoubleSupplier minGasHsmlSupplier;
    /** {@code All.MinGasHsml} of this call, read from the supplier at the start of {@link #compute}. */
    private double minGasHsml;
    private final CpuTimers timers;
    /** Side of the periodic box, 0 if not periodic. */
    private final double periodicBox;
    private final PrintStream log;
    private final Exporter exporter;
    private final DensityKernel kernel = new DensityKernel();
    /** Converged in this call (C: negative {@code Ti_endstep}). */
    private final boolean[] converged;
    private final long[] counts = new long[2];
    private final long[] totals = new long[2];

    private Octree tree;
    private DensityEvaluator evaluator;
    private int tiCurrent;
    private long lastIterations;
    private long lastExportRounds;

    /**
     * @param params     {@code DesNumNgb}, {@code MaxNumNgbDeviation}, {@code BufferSize},
     *                   {@code PeriodicBoundariesOn}, {@code BoxSize}
     * @param p          the local particles, gas first; the tree passed to {@link #compute} must have been built
     *                   on them
     * @param minGasHsml {@code All.MinGasHsml}, read at every {@link #compute}
     * @param timers     receives the times as density.c reports them; may be null
     * @param log        receives the {@code ngb iteration} lines on rank 0 and the per-particle diagnostics of
     *                   the last ten passes on every rank that has one (C prints both to stdout); may be null
     * @throws IllegalArgumentException if the buffer holds no more than {@code NTask} records
     */
    public Density(Communicator c, Parameters params, Particles p, DoubleSupplier minGasHsml, CpuTimers timers,
            PrintStream log) {
        this(c, params, p, minGasHsml, timers, log, BunchSizes.density(params.getInt(Param.BufferSize)));
    }

    private Density(Communicator c, Parameters params, Particles p, DoubleSupplier minGasHsml, CpuTimers timers,
            PrintStream log, int bunchSize) {
        this.c = c;
        this.particles = p;
        this.desNumNgb = params.getDouble(Param.DesNumNgb);
        this.maxNumNgbDeviation = params.getDouble(Param.MaxNumNgbDeviation);
        this.minGasHsmlSupplier = minGasHsml;
        this.minGasHsml = minGasHsml.getAsDouble();
        this.timers = timers;
        this.periodicBox = params.periodicBox();
        this.log = log;
        this.exporter = new Exporter(c, bunchSize, DensityCodec.REQUEST_BYTES, DensityCodec.RESULT_BYTES);
        this.converged = new boolean[p.sphCapacity()];
    }

    /** An instance whose export buffers hold exactly {@code bunchSize} records (tests of tiny buffers). */
    static Density withBunchSize(Communicator c, Parameters params, Particles p, DoubleSupplier minGasHsml,
            CpuTimers timers, PrintStream log, int bunchSize) {
        return new Density(c, params, p, minGasHsml, timers, log, bunchSize);
    }

    /**
     * Computes the density of the gas particles {@code [0, gasCount())} with {@code tiEndStep == tiCurrent}
     * (density.c:56-459). {@code Left} and {@code Right} are reset for every gas particle. Collective: every rank
     * calls it, with or without gas.
     *
     * @param tree             this rank's tree over the particles of the constructor, pseudo particles synchronised
     * @param tiCurrent        {@code All.Ti_Current}
     * @param timebaseInterval {@code All.Timebase_interval}
     * @throws IllegalStateException on every rank, if the iteration needs more than {@link #MAXITER} repeats or
     *                               a particle ends without bracket ({@code endrun(1155)}, {@code endrun(8188)})
     */
    public void compute(Octree tree, int tiCurrent, double timebaseInterval) {
        final long tCall = CpuTimers.start();
        bind(tree);
        this.tiCurrent = tiCurrent;
        minGasHsml = minGasHsmlSupplier.getAsDouble();
        final int nGas = particles.gasCount();
        final double[] left = particles.left();
        final double[] right = particles.right();
        for (int i = 0; i < nGas; i++) {
            left[i] = 0;
            right[i] = 0;
            converged[i] = false;
        }

        double timeComp = 0;
        double timeComm = 0;
        double timeImbalance = 0;
        double tstartNgb = 0;
        double tendNgb = 0;
        int iter = 0;
        long rounds = 0;
        long ntot;
        do {
            exporter.run(nGas, kernel, TAG_DENS_A, TAG_DENS_B);
            timeComp += exporter.walkSeconds();
            timeComm += exporter.commSeconds();
            timeImbalance += exporter.imbalanceSeconds();
            rounds += exporter.iterations();
            lastExportRounds = rounds;

            // do final operations on results
            final double tstart = c.wtime();
            long npleft = 0;
            long noBracket = 0;
            for (int i = 0; i < nGas; i++) {
                if (kernel.selected(i)) {
                    finalOperations(particles, i, tiCurrent, timebaseInterval);
                    // now check whether we had enough neighbours
                    int s = updateHsml(i, iter);
                    if (s == REPEAT) {
                        npleft++;
                    } else if (s == NO_BRACKET) {
                        noBracket++;
                    }
                }
            }
            timeComp += c.wtime() - tstart;

            counts[0] = npleft;
            counts[1] = noBracket;
            c.allreduce(counts, totals, 2, ReduceOp.SUM);
            if (totals[1] > 0) {
                throw new IllegalStateException(NO_BRACKET_MESSAGE);
            }
            ntot = totals[0];
            if (ntot > 0) {
                if (iter == 0) {
                    tstartNgb = c.wtime();
                }
                iter++;
                if (c.rank() == 0 && log != null) {
                    log.print(String.format(Locale.ROOT, "ngb iteration %d: need to repeat for %d%09d particles.\n",
                            iter, ntot / 1000000000L, ntot % 1000000000L));
                    log.flush();
                }
                if (iter > MAXITER) {
                    lastIterations = iter;
                    throw new IllegalStateException(FAIL_MESSAGE);
                }
            } else {
                tendNgb = c.wtime();
            }
        } while (ntot > 0);
        lastIterations = iter;

        if (timers != null) {
            timers.add(CpuTimers.Category.HYD_COMP_WALK, timeComp);
            timers.add(CpuTimers.Category.HYD_COMM_SUMM, timeComm);
            timers.add(CpuTimers.Category.HYD_IMBALANCE, timeImbalance);
            timers.add(CpuTimers.Category.ENSURE_NGB, iter > 0 ? tendNgb - tstartNgb : 0);
            timers.stop(CpuTimers.Category.HYDRO, tCall);
        }
    }

    /** Number of repeated passes of the last {@link #compute} ({@code iter}; 0 if the first pass sufficed). */
    public long lastIterations() {
        return lastIterations;
    }

    /** Export rounds of the last {@link #compute}, summed over its passes (for tests). */
    long lastExportRounds() {
        return lastExportRounds;
    }

    private void bind(Octree t) {
        if (t != tree) {
            tree = t;
            evaluator = new DensityEvaluator(t, particles, new NeighbourSearch(t, particles, periodicBox),
                    periodicBox);
        }
    }

    /**
     * The final operations of density.c:291-311 on the accumulated sums of particle {@code i}, in C's order:
     * the raw {@code dhsml} sum becomes the correction factor, the curl and the divergence are divided by the
     * density, and the pressure is predicted to the integer midpoint of the step.
     */
    static void finalOperations(Particles p, int i, int tiCurrent, double timebaseInterval) {
        final double[] density = p.density();
        final double[] hsml = p.hsml();
        final double[] dhsml = p.dhsmlDensityFactor();
        final double[] rot = p.rot();
        final double rho = density[i];

        dhsml[i] = 1 / (1 + hsml[i] * dhsml[i] / (Kernel.NUMDIMS * rho));

        p.curlVel()[i] = Math.sqrt(rot[3 * i] * rot[3 * i] + rot[3 * i + 1] * rot[3 * i + 1]
                + rot[3 * i + 2] * rot[3 * i + 2]) / rho;

        p.divVel()[i] /= rho;

        final double dtEntr = (tiCurrent - (p.tiBegStep()[i] + p.tiEndStep()[i]) / 2) * timebaseInterval;

        p.pressure()[i] = (p.entropy()[i] + p.dtEntropy()[i] * dtEntr) * Math.pow(rho, PhysicalConstants.GAMMA);
    }

    /**
     * The convergence test and the smoothing-length update of density.c:314-387 for particle {@code i} of pass
     * {@code iter}: accepts it if the neighbour number is in the band (or above it at the {@code MinGasHsml}
     * floor) or if its bracket is tight; otherwise narrows {@code Left}/{@code Right} and sets the next
     * {@code hsml} by volume bisection, a one-sided Newton step or a factor 1.26.
     *
     * @return {@link #CONVERGED}, {@link #REPEAT} or {@link #NO_BRACKET}
     */
    int updateHsml(int i, int iter) {
        final double[] hsml = particles.hsml();
        final double[] left = particles.left();
        final double[] right = particles.right();
        final double numNgb = particles.numNgb()[i];

        if (numNgb < (desNumNgb - maxNumNgbDeviation)
                || (numNgb > (desNumNgb + maxNumNgbDeviation) && hsml[i] > (1.01 * minGasHsml))) {
            // need to redo this particle
            if (left[i] > 0 && right[i] > 0) {
                if ((right[i] - left[i]) < 1.0e-3 * left[i]) {
                    // this one should be ok
                    converged[i] = true;
                    return CONVERGED;
                }
            }

            if (numNgb < (desNumNgb - maxNumNgbDeviation)) {
                left[i] = hsml[i] > left[i] ? hsml[i] : left[i]; // dmax
            } else {
                if (right[i] != 0) {
                    if (hsml[i] < right[i]) {
                        right[i] = hsml[i];
                    }
                } else {
                    right[i] = hsml[i];
                }
            }

            if (iter >= MAXITER - 10 && log != null) {
                final double[] pos = particles.pos();
                log.print(String.format(Locale.ROOT,
                        "i=%d task=%d ID=%d Hsml=%g Left=%g Right=%g Ngbs=%g Right-Left=%g\n   pos=(%g|%g|%g)\n",
                        i, c.rank(), particles.id()[i], hsml[i], left[i], right[i], (double) (float) numNgb,
                        right[i] - left[i], pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]));
                log.flush();
            }

            if (right[i] > 0 && left[i] > 0) {
                hsml[i] = Math.pow(0.5 * (Math.pow(left[i], 3) + Math.pow(right[i], 3)), 1.0 / 3);
            } else {
                if (right[i] == 0 && left[i] == 0) {
                    return NO_BRACKET; // can't occur
                }
                final boolean newton = particles.type()[i] == 0
                        && Math.abs(numNgb - desNumNgb) < 0.5 * desNumNgb;
                if (right[i] == 0 && left[i] > 0) {
                    if (newton) {
                        hsml[i] *= 1 - (numNgb - desNumNgb) / (Kernel.NUMDIMS * numNgb)
                                * particles.dhsmlDensityFactor()[i];
                    } else {
                        hsml[i] *= 1.26;
                    }
                }
                if (right[i] > 0 && left[i] == 0) {
                    if (newton) {
                        hsml[i] *= 1 - (numNgb - desNumNgb) / (Kernel.NUMDIMS * numNgb)
                                * particles.dhsmlDensityFactor()[i];
                    } else {
                        hsml[i] /= 1.26;
                    }
                }
            }

            if (hsml[i] < minGasHsml) {
                hsml[i] = minGasHsml;
            }
            return REPEAT;
        }
        converged[i] = true;
        return CONVERGED;
    }

    /** Mode 0 and mode 1 of {@code density_evaluate} with the density records. */
    private final class DensityKernel implements Exporter.Kernel {

        private final DensityEvaluator.Sums sums = new DensityEvaluator.Sums();
        private final DensityCodec.Request request = new DensityCodec.Request();
        private final DensityCodec.Result result = new DensityCodec.Result();
        private final double[] pos = new double[3];
        private final double[] vel = new double[3];

        /** Active ({@code tiEndStep == tiCurrent}) and not yet converged in this call. */
        @Override
        public boolean selected(int i) {
            return particles.tiEndStep()[i] == tiCurrent && !converged[i];
        }

        @Override
        public double evaluateLocal(int i, boolean[] exportFlag) {
            final double[] ppos = particles.pos();
            final double[] vp = particles.velPred();
            evaluator.evaluate(ppos[3 * i], ppos[3 * i + 1], ppos[3 * i + 2], vp[3 * i], vp[3 * i + 1],
                    vp[3 * i + 2], particles.hsml()[i], exportFlag, sums);
            particles.numNgb()[i] = sums.ngb;
            particles.density()[i] = sums.rho;
            particles.divVel()[i] = sums.div;
            particles.dhsmlDensityFactor()[i] = sums.dhsml;
            final double[] rot = particles.rot();
            rot[3 * i] = sums.rot0;
            rot[3 * i + 1] = sums.rot1;
            rot[3 * i + 2] = sums.rot2;
            return 0;
        }

        @Override
        public void packRequest(int i, byte[] b, int off) {
            final double[] ppos = particles.pos();
            final double[] vp = particles.velPred();
            for (int k = 0; k < 3; k++) {
                pos[k] = ppos[3 * i + k];
                vel[k] = vp[3 * i + k];
            }
            DensityCodec.packRequest(pos, vel, particles.hsml()[i], i, b, off);
        }

        @Override
        public double evaluateImported(byte[] in, int inOff, byte[] out, int outOff) {
            DensityCodec.unpackRequest(in, inOff, request);
            evaluator.evaluate(request.pos[0], request.pos[1], request.pos[2], request.vel[0], request.vel[1],
                    request.vel[2], request.hsml, null, sums);
            DensityCodec.packResult(sums.rho, sums.div, sums.rot0, sums.rot1, sums.rot2, sums.dhsml, sums.ngb, out,
                    outOff);
            return 0;
        }

        @Override
        public void addResult(int i, byte[] b, int off) {
            DensityCodec.unpackResult(b, off, result);
            particles.numNgb()[i] += result.ngb;
            particles.density()[i] += result.rho;
            particles.divVel()[i] += result.div;
            particles.dhsmlDensityFactor()[i] += result.dhsmlDensity;
            final double[] rot = particles.rot();
            rot[3 * i] += result.rot[0];
            rot[3 * i + 1] += result.rot[1];
            rot[3 * i + 2] += result.rot[2];
        }
    }
}
