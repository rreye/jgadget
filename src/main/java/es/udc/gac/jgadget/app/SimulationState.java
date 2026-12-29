// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (restart.c, begrun.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.GravitySolver;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.pm.PmRegion;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.integrate.SyncPoint;
import es.udc.gac.jgadget.io.IcInfo;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.RestartHeader;
import es.udc.gac.jgadget.timing.CpuTimers;
import java.io.DataInput;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.function.UnaryOperator;

/**
 * The state of one rank read from what {@link Simulation#writeState} wrote, between the two halves of a restart:
 * {@link #read} is local, because the ranks read their files in turns and must not communicate meanwhile, and
 * {@link Simulation#resume} then builds the run from it, collectively. It serves one {@code resume}: the simulation
 * takes over its particles and its tree.
 */
public final class SimulationState {

    /** The parameters of the resumed run. */
    final Parameters params;
    final IcInfo icInfo;
    /** The softenings at the saved time, the ones the tree was read with. */
    final Softening softening;
    final int step;
    final int snapshotFileCount;
    final double timeLastStatistics;
    final double[] cpuSeconds;
    /** The region of a non-periodic PM run, else {@code null}. */
    final PmRegion pmRegion;
    final Particles particles;
    final DomainDecomposition.State domain;
    final GravitySolver.State gravity;

    // The integer times, not final because of readjustTimebase
    Timeline timeline;
    SyncPoint.State syncPoint;
    /** {@code null} without PM. */
    PmSteps.State pmSteps;

    private SimulationState(int rank, RestartHeader header, BuildOptions options,
            UnaryOperator<Parameters> resumedParams, DataInput in) throws IOException {
        int nTask = header.nTask();
        params = resumedParams.apply(Parameters.readState(in));
        icInfo = IcInfo.readState(in);
        timeline = Timeline.readState(in);
        syncPoint = SyncPoint.State.read(in);
        step = in.readInt();
        if (step < 1 || step != header.step()) {
            throw new IOException("damaged restart file: its header is of step " + header.step()
                    + " and its contents of step " + step);
        }
        snapshotFileCount = in.readInt();
        timeLastStatistics = in.readDouble();
        cpuSeconds = CpuTimers.readState(in);
        pmSteps = options.pmGrid() > 0 ? PmSteps.State.read(in) : null;
        pmRegion = options.pmGrid() > 0 && !options.periodic() ? PmRegion.readState(in) : null;

        // C saves the table; set_softenings gives the same bits, since it depends only on the time and on parameters
        // that can't be changed, and its last call was at this time
        softening = Softening.create(params);
        softening.update(syncPoint.time(), timeline.comoving());

        double partAllocFactor = params.getDouble(Param.PartAllocFactor);
        particles = Particles.readState(in, Particles.maxPart(partAllocFactor, icInfo.totNumPart(), nTask),
                Particles.maxPart(partAllocFactor, icInfo.totNumGas(), nTask));
        domain = DomainDecomposition.readState(in, nTask);
        gravity = GravitySolver.readState(in, particles, softening, params.getDouble(Param.TreeAllocFactor),
                TopLevel.of(domain.extent(), domain.topTree(), domain.split(), rank));
    }

    /**
     * Reads the state of rank {@code rank}, all that {@link Simulation#writeState} wrote. Local.
     *
     * @param header        the header of the file, already checked: {@code NTask} and the step
     * @param options       the build options of this run, the same as those of the run saved
     * @param resumedParams gives the parameters of this run from the saved ones. Only the parameters that C takes from
     *     the new parameter file may differ; the new {@code PartAllocFactor} and {@code TreeAllocFactor} size the
     *     particle store and the tree. Called once, on every rank; must not communicate
     * @throws IOException if the data can't be read or are not of the step of the header, or if the particles or the
     *     tree of this rank do not fit with the new {@code PartAllocFactor} and {@code TreeAllocFactor}
     */
    public static SimulationState read(int rank, RestartHeader header, BuildOptions options,
            UnaryOperator<Parameters> resumedParams, DataInput in) throws IOException {
        return new SimulationState(rank, header, options, resumedParams, in);
    }

    /**
     * Checks that the files of all the ranks are of the same moment of the same run, as far as the times tell: C
     * compares {@code Time} with that of task 0 ({@code endrun(16)}); here also {@code Ti_Current} and the timeline,
     * since after step 0 {@code Time} is the same in every run. All bit for bit. Collective, and the first thing to do
     * after reading: anything that branches on these values would leave the ranks waiting for each other.
     *
     * @throws IOException on every rank, with the same message, which names the first task that differs
     */
    void checkSameTimes(Communicator c) throws IOException {
        byte[] mine = times();
        byte[] root = mine.clone();
        c.bcast(root, 0, root.length, 0);
        int[] first = new int[1];
        c.allreduce(new int[] {Arrays.equals(mine, root) ? c.size() : c.rank()}, first, 1, ReduceOp.MIN);
        if (first[0] < c.size()) {
            c.bcast(mine, 0, mine.length, first[0]);
            throw new IOException("task " + first[0] + ": its restart file is not consistent with the one on task 0,"
                    + " it is of another run or moment: " + describe(mine) + " instead of " + describe(root));
        }
    }

    /** {@code Time}, {@code Ti_Current} and the timeline, before {@link #readjustTimebase}. */
    private byte[] times() {
        return ByteBuffer.allocate(4 * Double.BYTES + 2 * Integer.BYTES).putDouble(syncPoint.time())
                .putDouble(timeline.timeBegin()).putDouble(timeline.timeMax()).putDouble(timeline.timebaseInterval())
                .putInt(syncPoint.tiCurrent()).putInt(timeline.comoving() ? 1 : 0).array();
    }

    private static String describe(byte[] times) {
        ByteBuffer b = ByteBuffer.wrap(times);
        return "Time=" + b.getDouble() + ", TimeBegin=" + b.getDouble() + ", TimeMax=" + b.getDouble()
                + ", Timebase_interval=" + b.getDouble() + ", Ti_Current=" + b.getInt() + ", comoving=" + b.getInt();
    }

    /**
     * Adapts the integer times to the {@code TimeMax} of the resumed run ({@code readjust_timebase}): the current time,
     * the PM step and the steps of the particles. As in C, {@code Time}, {@code TimeStep} and
     * {@code TimeLastStatistics} stay, although an odd {@code Ti_Current} is truncated. Nothing in the tree or the
     * domain is an integer time. Local, with the same outcome on every rank. To be called before anything is built from
     * the timeline.
     *
     * @throws ParameterException if {@code TimeMax} has been reduced; nothing is changed then
     */
    void readjustTimebase() throws ParameterException {
        Timeline.Readjusted r = timeline.readjust(params.getDouble(Param.TimeMax));
        long divisor = r.tickDivisor();
        timeline = r.timeline();
        syncPoint = new SyncPoint.State((int) (syncPoint.tiCurrent() / divisor), syncPoint.time(),
                syncPoint.timeStep());
        if (pmSteps != null) {
            pmSteps = new PmSteps.State((int) (pmSteps.begStep() / divisor), (int) (pmSteps.endStep() / divisor));
        }
        int[] tiBegStep = particles.tiBegStep();
        int[] tiEndStep = particles.tiEndStep();
        for (int i = 0; i < particles.count(); i++) {
            tiBegStep[i] = (int) (tiBegStep[i] / divisor);
            tiEndStep[i] = (int) (tiEndStep[i] / divisor);
        }
    }

    /** The parameters of the resumed run, as {@code resumedParams} gave them: for the logs and the outputs. */
    public Parameters params() {
        return params;
    }
}
