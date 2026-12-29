// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (hydra.c: hydro_force), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.BunchSizes;
import es.udc.gac.jgadget.gravity.Exporter;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;

/**
 * Gadget-2's {@code hydro_force()}: the SPH acceleration, the viscous entropy rate and the maximum signal velocity
 * of the active gas particles ({@code tiEndStep == tiCurrent}).
 *
 * <p>One {@link Exporter#run} of the export/import machine of {@code gravity_tree} with the 112-byte
 * {@code hydrodata_in} and 40-byte {@code hydrodata_out} records ({@link HydroCodec}), as one pass of
 * {@link Density}. The local sums are assigned ({@code hydro_evaluate} mode 0); the remote partials are merged
 * afterwards in ascending {@code ngrp}: {@code HydroAccel += Acc}, {@code DtEntropy += DtEntropy} and
 * {@code MaxSignalVel} by maximum (hydra.c:280-286). The Balsara factor {@code F1} and the {@code Timestep} of a
 * target are computed by its owner, both for its own walk and for its export record (hydra.c:155-161, 378-382).
 * After all rounds {@code DtEntropy} of every active particle is multiplied once by
 * {@code GAMMA_MINUS1 / (hubble_a2 * Density^GAMMA_MINUS1)} (hydra.c:317-320; {@code SPH_BND_PARTICLES} off).
 *
 * <p>Timings: the walk and the final loop go to {@code HYD_COMP_WALK}, the exchanges to {@code HYD_COMM_SUMM},
 * the count gathers and the barrier to {@code HYD_IMBALANCE}, the whole call to {@code HYDRO} (C charges the call to
 * {@code CPU_Hydro} in accel.c). Unlike {@code density()}, nothing goes to {@code ENSURE_NGB}.
 *
 * <p>Not thread safe. The export buffers are allocated in the constructor; the neighbour search and the evaluator
 * are allocated again only when {@link #compute} gets a different tree object or time base.
 */
public final class HydroForce {

    /** Message tag of the hydro requests ({@code TAG_HYDRO_A}, tags.h). */
    public static final int TAG_HYDRO_A = 22;
    /** Message tag of the hydro results ({@code TAG_HYDRO_B}, tags.h). */
    public static final int TAG_HYDRO_B = 23;

    private final Communicator c;
    private final Particles particles;
    private final double artBulkViscConst;
    private final CpuTimers timers;
    /** Side of the periodic box, 0 if not periodic. */
    private final double periodicBox;
    private final Exporter exporter;
    private final HydroKernel kernel = new HydroKernel();

    private Octree tree;
    private double timebaseInterval = Double.NaN;
    private HydroEvaluator evaluator;
    private int tiCurrent;
    /** {@code fac_mu} of the current call, for {@code F1}. */
    private double facMu = 1.0;
    private long lastExportRounds;
    private long lastExports;

    /**
     * @param params {@code ArtBulkViscConst}, {@code BufferSize}, {@code PeriodicBoundariesOn}, {@code BoxSize}
     * @param p      the local particles, gas first; the tree passed to {@link #compute} must have been built on them
     * @param timers receives the times as hydra.c reports them; may be null
     * @throws IllegalArgumentException if the buffer holds no more than {@code NTask} records
     */
    public HydroForce(Communicator c, Parameters params, Particles p, CpuTimers timers) {
        this(c, params, p, timers, BunchSizes.hydro(params.getInt(Param.BufferSize)));
    }

    private HydroForce(Communicator c, Parameters params, Particles p, CpuTimers timers, int bunchSize) {
        this.c = c;
        this.particles = p;
        this.artBulkViscConst = params.getDouble(Param.ArtBulkViscConst);
        this.timers = timers;
        this.periodicBox = params.periodicBox();
        this.exporter = new Exporter(c, bunchSize, HydroCodec.REQUEST_BYTES, HydroCodec.RESULT_BYTES);
    }

    /** An instance whose export buffers hold exactly {@code bunchSize} records (tests of tiny buffers). */
    static HydroForce withBunchSize(Communicator c, Parameters params, Particles p, CpuTimers timers,
            int bunchSize) {
        return new HydroForce(c, params, p, timers, bunchSize);
    }

    /**
     * Computes {@code hydroAccel}, {@code dtEntropy} and {@code maxSignalVel} of the gas particles
     * {@code [0, gasCount())} with {@code tiEndStep == tiCurrent} (hydra.c:50-346); the other particles are left
     * untouched but serve as neighbours with their stored data. The density and {@code force_update_hmax} must have
     * been done on {@code tree}. Collective: every rank calls it, with or without gas.
     *
     * @param tree             this rank's tree over the particles of the constructor, with {@code hmax} up to date
     * @param tiCurrent        {@code All.Ti_Current}
     * @param timebaseInterval {@code All.Timebase_interval}
     * @param factors          the comoving factors of the current time (hydra.c:78-97)
     */
    public void compute(Octree tree, int tiCurrent, double timebaseInterval, HydroFactors factors) {
        final long tCall = CpuTimers.start();
        bind(tree, timebaseInterval);
        evaluator.setFactors(factors);
        this.tiCurrent = tiCurrent;
        this.facMu = factors.facMu();
        final int nGas = particles.gasCount();

        exporter.run(nGas, kernel, TAG_HYDRO_A, TAG_HYDRO_B);
        double timeComp = exporter.walkSeconds();
        final double timeComm = exporter.commSeconds();
        final double timeImbalance = exporter.imbalanceSeconds();
        lastExportRounds = exporter.iterations();
        lastExports = exporter.nExport();

        // do final operations on results
        final double tstart = c.wtime();
        final int[] tiEndStep = particles.tiEndStep();
        final double[] dtEntropy = particles.dtEntropy();
        final double[] density = particles.density();
        final double hubbleA2 = factors.hubbleA2();
        for (int i = 0; i < nGas; i++) {
            if (tiEndStep[i] == tiCurrent) {
                dtEntropy[i] *= GAMMA_MINUS1 / (hubbleA2 * Math.pow(density[i], GAMMA_MINUS1));
            }
        }
        timeComp += c.wtime() - tstart;

        if (timers != null) {
            timers.add(CpuTimers.Category.HYD_COMP_WALK, timeComp);
            timers.add(CpuTimers.Category.HYD_COMM_SUMM, timeComm);
            timers.add(CpuTimers.Category.HYD_IMBALANCE, timeImbalance);
            timers.stop(CpuTimers.Category.HYDRO, tCall);
        }
    }

    /** Export rounds of the last {@link #compute} (for tests). */
    long lastExportRounds() {
        return lastExportRounds;
    }

    /** Export records queued by this rank in the last {@link #compute} (for tests). */
    long lastExports() {
        return lastExports;
    }

    private void bind(Octree t, double tbi) {
        if (t != tree || Double.doubleToLongBits(tbi) != Double.doubleToLongBits(timebaseInterval)) {
            tree = t;
            timebaseInterval = tbi;
            evaluator = new HydroEvaluator(t, particles, new NeighbourSearch(t, particles, periodicBox),
                    artBulkViscConst, tbi, periodicBox);
        }
    }

    /**
     * The Balsara factor of a target (hydra.c:158-161, 379-382): {@code soundspeed_i = sqrt(GAMMA * P / rho)} and
     * {@code |div| / (|div| + curl + 0.0001 * soundspeed_i / hsml / fac_mu)}, divided by {@code hsml} first, unlike
     * the {@code f2} of the neighbours.
     */
    static double f1(double divVel, double curlVel, double pressure, double density, double hsml, double facMu) {
        final double soundspeedI = Math.sqrt(GAMMA * pressure / density);
        return Math.abs(divVel) / (Math.abs(divVel) + curlVel + 0.0001 * soundspeedI / hsml / facMu);
    }

    private double f1(int i) {
        return f1(particles.divVel()[i], particles.curlVel()[i], particles.pressure()[i], particles.density()[i],
                particles.hsml()[i], facMu);
    }

    /** Writes the {@code hydrodata_in} record of local gas particle {@code i} (hydra.c:145-163). */
    void packRequest(int i, byte[] b, int off) {
        kernel.packRequest(i, b, off);
    }

    /** Mode 0 and mode 1 of {@code hydro_evaluate} with the hydro records. */
    private final class HydroKernel implements Exporter.Kernel {

        private final HydroEvaluator.Sums sums = new HydroEvaluator.Sums();
        private final HydroCodec.Request request = new HydroCodec.Request();
        private final HydroCodec.Result result = new HydroCodec.Result();
        private final double[] pos = new double[3];
        private final double[] vel = new double[3];

        /** Active: {@code tiEndStep == tiCurrent}. */
        @Override
        public boolean selected(int i) {
            return particles.tiEndStep()[i] == tiCurrent;
        }

        @Override
        public double evaluateLocal(int i, boolean[] exportFlag) {
            final double[] ppos = particles.pos();
            final double[] vp = particles.velPred();
            evaluator.evaluate(ppos[3 * i], ppos[3 * i + 1], ppos[3 * i + 2], vp[3 * i], vp[3 * i + 1],
                    vp[3 * i + 2], particles.hsml()[i], particles.mass()[i], particles.density()[i],
                    particles.pressure()[i], f1(i), particles.dhsmlDensityFactor()[i],
                    particles.tiEndStep()[i] - particles.tiBegStep()[i], exportFlag, sums);
            final double[] acc = particles.hydroAccel();
            acc[3 * i] = sums.acc0;
            acc[3 * i + 1] = sums.acc1;
            acc[3 * i + 2] = sums.acc2;
            particles.dtEntropy()[i] = sums.dtEntropy;
            particles.maxSignalVel()[i] = sums.maxSignalVel;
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
            HydroCodec.packRequest(pos, vel, particles.hsml()[i], particles.mass()[i], particles.density()[i],
                    particles.pressure()[i], f1(i), particles.dhsmlDensityFactor()[i],
                    particles.tiEndStep()[i] - particles.tiBegStep()[i], i, b, off);
        }

        @Override
        public double evaluateImported(byte[] in, int inOff, byte[] out, int outOff) {
            HydroCodec.unpackRequest(in, inOff, request);
            evaluator.evaluate(request.pos[0], request.pos[1], request.pos[2], request.vel[0], request.vel[1],
                    request.vel[2], request.hsml, request.mass, request.density, request.pressure, request.f1,
                    request.dhsmlDensityFactor, request.timestep, null, sums);
            HydroCodec.packResult(sums.acc0, sums.acc1, sums.acc2, sums.dtEntropy, sums.maxSignalVel, out, outOff);
            return 0;
        }

        @Override
        public void addResult(int i, byte[] b, int off) {
            HydroCodec.unpackResult(b, off, result);
            final double[] acc = particles.hydroAccel();
            for (int k = 0; k < 3; k++) {
                acc[3 * i + k] += result.acc[k];
            }
            particles.dtEntropy()[i] += result.dtEntropy;
            if (particles.maxSignalVel()[i] < result.maxSignalVel) {
                particles.maxSignalVel()[i] = result.maxSignalVel;
            }
        }
    }
}
